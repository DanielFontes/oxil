# ADR 0002: Zero-Copy PLE `mmap` Offload and Hardware Memory Profiles (`v0.1.2` -> `v0.2`)

- **Status**: Proposed (`v0.1.2` implementation in progress)
- **Target Hardware**: Apple Silicon unified memory Macs (`64+ GB`, `48 GB`, `32-36 GB`, `24 GB`, with `16 GB` and `8 GB` roadmap tiers)
- **Scope**: Memory-mapped safetensors row streaming for Per-Layer Embedding (PLE) tables + transparent per-RAM-tier configuration profiles

## 1. Context

In `v0.1.x`, `oxil` loads the full `Qwen4-35B-A3B` MLX 4-bit checkpoint into unified GPU memory (`~34.5 GB` resident at boot), restricting comfortable usage to `48 GB+` Macs.

Inspecting on-disk safetensors byte budgets reveals that **over one-third of the model's weight footprint belongs to a single lookup table**: the Per-Layer Embedding (`PLE`) n-gram table at layer 1 (`128` shards or `16` per-head tables, `~20B` parameters total):

```text
+------------------------------------------+-------------+-------------+---------------+
| Checkpoint (Qwen4-35B-A3B MLX)           | Total disk  | PLE table   | Non-PLE core  |
+------------------------------------------+-------------+-------------+---------------+
| ukisai/Swift-Qwen4-35B-A3B-MLX-4bit      | 33.85 GB    | 11.52 GB    | 22.33 GB      |
| Qwen4-35B-A3B-Uncensored-oQ4e-mtp        | 35.22 GB    | 12.80 GB    | 22.42 GB      |
| mlx-community/Qwen4-35B-A3B-oQ3e-mtp     | 30.86 GB    | 12.78 GB    | 18.08 GB      |
| mlx-community/Qwen4-35B-A3B-3bit         | 25.22 GB    |  9.00 GB    | 16.22 GB      |
| AtomicChat/Qwen4-35B-A3B-MLX-AD-2bit     | 20.36 GB    |  6.32 GB    | 14.04 GB      |
+------------------------------------------+-------------+-------------+---------------+
```

Crucially, unlike dense/MoE matmul weights that stream gigabytes per token, PLE performs **sparse `O(1)` hash lookups**:
- Each decoded token reads exactly **16 rows** (`16 * 72 B = 1.15 KB` at 4-bit `group_size=64`).
- Even with `DFlash2` (`L = 8`), a full verify batch reads only `128` rows (**`9.2 KB`**).
- Holding `11.5 - 12.8 GB` of cold n-gram rows pinned in wired Metal GPU memory wastes scarce unified RAM on `24-36 GB` Macs.

## 2. Design Principles

1. **Zero silent quality degradation**: default profiles never drop KV tokens or silently swap quantization precision. Any lossy context-reduction strategy is explicit, opt-in, and clearly labeled with its trade-off.
2. **Bit-exact PLE parity (`KL = 0.000`)**: offloaded PLE rows are read in their native quantized safetensors representation and passed directly to MLX's `dequantize_affine`, guaranteeing exact numerical parity with RAM-resident PLE across all MLX affine bit-widths (`2/3/4/5/6/8`-bit).
3. **Transparent 3-choice UX per RAM tier**: when memory is constrained, `oxil doctor` and `oxil setup` present up to three clear options instead of forcing a single compromise:
   - **Choice 1 (Default / Exact)**: keep full model quality with a safe bounded context window (`TQ4` exact KV, `0` silent truncation).
   - **Choice 2 (Extended context / Opt-in KV reduction)**: keep the same model weights, extend usable context by opting into bounded KV reduction (scheduled for `v0.2` after dedicated recall benchmarks).
   - **Choice 3 (Tighter model + Intact context)**: pick a smaller verified checkpoint (e.g. `oQ3e-mtp` / `3-bit` / `AD-2bit`, and future `<= 16 GB` architectures in `v0.2`) to preserve a long, untouched exact KV window.

## 3. Architecture

### 3.1 Zero-Copy Safetensors `mmap` Reader + Bounded Row LRU Cache

```text
  Token n-gram IDs (16 per token; 128 for DFlash2 L=8)
         |
         v
  +-------------------------------+   hit (~50 ns, 0 page faults)
  | QuantizedRowCache (RAM slab)  |-------------------------------+
  | Default 64 MiB (~890K rows)   |                               |
  | Key: (table_id, row_idx)      |                               |
  | Val: raw [w | scales | bias]  |                               |
  +-------------------------------+                               |
         | miss                                                   |
         v                                                        v
  +-------------------------------+                     +---------------------+
  | MmapQuantizedTable            |  1x contiguous copy | Batch buffers       |
  | PROT_READ, MAP_SHARED         |-------------------->| w_buf, s_buf, b_buf |
  | madvise(MADV_RANDOM)          |  (~1.15 KB / token) +---------------------+
  +-------------------------------+                               |
                                                                  v
                                                        MlxBackend::dequantize_affine
                                                        (1 Metal launch, KL = 0.000)
```

Key properties:
- **No custom bit-unpacker**: delegating dequantization to `MlxBackend::dequantize_affine` automatically supports `2, 3, 4, 5, 6, 8`-bit affine quantization and `F16`/`BF16`/`F32` scales with zero divergence from `WeightStore::take_embedding`.
- **Flat-slab LRU cache (`QuantizedRowCache`)**: stores compact quantized row bytes (`72 B/row` for 4-bit, `3.5x` smaller than dequantized `BF16`) in one contiguous pre-allocated byte slab with intrusive `O(1)` doubly-linked LRU eviction, zero per-row heap allocations, and a hard byte ceiling.
- **`MADV_RANDOM` advisory**: prevents macOS from wasting unified memory and NVMe bandwidth on sequential page readahead during sparse hash lookups.
- **Dual key-layout support (PR #2)**: supports both sharded PLE tables (`ngram_embedding.shards.0..127`, used by `Swift-Qwen4`, `oQ4e-mtp`, `oQ3e-mtp`, `AD-2bit`) and per-head PLE tables (`ngram_embedding.0..15`, used by `mlx-community/Qwen4-35B-A3B-3bit`).

### 3.2 Hardware Memory Profiles

| Mac Unified RAM | Choice 1 (Default / Exact) | Choice 2 (Extended / Opt-in `v0.2`) | Choice 3 (Tighter Model + Intact Context) |
| :--- | :--- | :--- | :--- |
| **`64+ GB`** (`full`) | `Swift-Qwen4` 4-bit, PLE RAM, `TQ4` up to `500K-1M`, Dual-Drafter (`~35-43 GB`) | N/A (already up to `~1M` exact) | Same or higher-precision checkpoints |
| **`48 GB`** (`full` / `balanced`) | `Swift-Qwen4` 4-bit, PLE RAM (`~35 GB`), `128K-256K` exact | `Swift-Qwen4` 4-bit + PLE `mmap` (`~24 GB`), `500K-1M` exact (`TQ4`) | `oQ3e-mtp` + PLE `mmap` (`~19 GB`), full `1M` exact + room for local IDE/apps |
| **`32-36 GB`** (`balanced`) | `Swift-Qwen4` 4-bit + PLE `mmap` + `TQ4` (`~24-25 GB`), `64K-128K` exact | `Swift-Qwen4` 4-bit + PLE `mmap` + opt-in KV reduction (`256K-512K`) | `oQ3e-mtp` or `3-bit` + PLE `mmap` + `TQ4` (`~18-24 GB`), `500K-1M` intact |
| **`24 GB`** (`compact`) | `oQ3e-mtp` / `3-bit` + PLE `mmap` + `TQ4` (`~17-19 GB`), `32K-64K` exact | `3-bit` + PLE `mmap` + opt-in KV reduction (`128K-256K`) | `AD-2bit` + PLE `mmap` (`~15 GB`, `128K-256K` intact) or `v0.2` 10-12 GB models |
| **`16 GB`** (`v0.2` target) | Dedicated `8-10 GB` architectures (e.g. smaller `Qwen4`, `Inkling-2-Mini`, `Bonsai 2.5`) | Opt-in KV reduction for longer sessions | Tighter 3-bit/4-bit sub-10B models + intact context |
| **`8 GB`** (`v0.3` target) | Dedicated `3-4.5 GB` edge models + `TQ4` + speculative decoding | Opt-in KV reduction | Sub-4B quantized models + intact context |

Auto-policy (`--ple-offload auto`, default in PR #3):
- `total_ram_gb <= 40` -> `Mmap` (keeps `>= 8 GB` headroom for macOS + KV cache).
- `total_ram_gb > 40` -> `Ram` (preserves maximum speed on `48-128+ GB` Macs, with explicit `--ple-offload mmap` available for users who want lower RAM footprint).

## 4. Incremental Rollout Plan (`v0.1.2`)

To keep every pull request small, reviewable, and independently verified by CI:

1. **PR #1 (`feat/safetensors-mmap-reader`)**:
   - Add `RawDType` + `MlxBackend::tensor_from_raw_bytes` in `oxil-backend`.
   - Add `MmapFile`, `SafetensorsMmap`, `MmapQuantizedTable`, and `QuantizedRowCache` in `oxil-models`.
   - Verify header safety, LRU eviction, and bit-exact `dequantize_affine` parity across `2/3/4/8`-bit and `F16`/`BF16` scales.
2. **PR #2 (`feat/qwen4-ple-mmap-offload`)**:
   - Add `PleOffloadMode { Auto, Ram, Mmap }` and `PleBacking::{Ram, Mmap}` to `PleLayer`.
   - Support both `ngram_embedding.shards.0..127` and `ngram_embedding.0..15` checkpoint layouts.
   - Verify `129/129` greedy bit-exact parity (`KL = 0.000`), RAM savings (`-11.5 GB`), and decode/prefill throughput on Apple Silicon.
3. **PR #3 (`feat/hardware-profiles-advisor`)**:
   - Add `HardwareProfile`, `--ple-offload auto|ram|mmap`, `oxil config set ple_offload`, and the 3-choice `oxil doctor` Memory Advisor with verified model presets.
   - Release `v0.1.2` and update `README.md` (`32 GB+` Apple Silicon support).

## 5. Risks and Mitigations

- **Cold page faults on random n-gram lookups**: mitigated by `MADV_RANDOM`, `64 MiB` compressed-row LRU cache (`~890K` hot rows), and Apple Silicon's `3-7 GB/s` NVMe SSD random read throughput (~`25-40 us` per cold 4 KB page). Live decode latency impact will be measured and published in PR #2 before enabling `Mmap` by default on `<= 40 GB` Macs.
- **Checkpoints with stripped PLE tensors**: some community 2-bit uploads remove PLE shard weights entirely. `oxil` strictly validates PLE tensor presence at load time and only curates checkpoints verified to retain complete weights.
- **Cross-version `libmlx` portability**: `tensor_from_raw_bytes` uses only MLX's public typed `mx::array(ptr, shape, dtype)` constructors with aligned stack/vector staging, avoiding internal `allocator::Data` ABI coupling.
