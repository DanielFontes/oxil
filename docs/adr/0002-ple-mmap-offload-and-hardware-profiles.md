# ADR 0002: Zero-Copy PLE `mmap` Offload and Hardware Memory Profiles (`v0.1.2` -> `v0.2`)

- **Status**: Accepted (shipped in `v0.1.2`, expanded to 6 tiers & full `{2,3,4,5,6,8}`-bit Metal in `v0.1.3`)
- **Target Hardware**: Apple Silicon unified memory Macs (`96+ GB`, `64 GB`, `48 GB`, `32-36 GB`, `24 GB`, with `< 24 GB` roadmap tiers)
- **Scope**: Memory-mapped safetensors row streaming for Per-Layer Embedding (PLE) tables + transparent per-RAM-tier configuration profiles

## 1. Context

In `v0.1.x`, `oxil` loads the full `Qwen4-35B-A3B` MLX 4-bit checkpoint into unified GPU memory (`~34.5 GB` resident at boot), restricting comfortable usage to `48 GB+` Macs.

Inspecting on-disk safetensors byte budgets reveals that **over one-third of the model's weight footprint belongs to a single lookup table**: the Per-Layer Embedding (`PLE`) n-gram table at layer 1 (`128` shards or `16` per-head tables, `~20B` parameters total):

```text
+------------------------------------------+-------------+-------------+---------------+
| Checkpoint (Qwen4-35B-A3B MLX, clean)    | Total disk  | PLE table   | Non-PLE core  |
+------------------------------------------+-------------+-------------+---------------+
| mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp | 62.05 GB    | 23.04 GB    | 39.01 GB      |
| ukisai/Swift-Qwen4-35B-A3B-MLX-6bit      | 47.73 GB    | 16.65 GB    | 31.08 GB      |
| ukisai/Swift-Qwen4-35B-A3B-MLX-4bit      | 33.85 GB    | 11.52 GB    | 22.33 GB      |
| mlx-community/Qwen4-35B-A3B-oQ4e-mtp     | 35.19 GB    | 12.77 GB    | 22.42 GB      |
| mlx-community/Qwen4-35B-A3B-oQ3e-mtp     | 30.86 GB    | 12.78 GB    | 18.08 GB      |
| mlx-community/Qwen4-35B-A3B-3bit-text    | 24.30 GB    |  8.93 GB    | 15.37 GB      |
| mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp   | 27.80 GB    | 12.78 GB    | 15.02 GB      |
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
   - **Choice 3 (Tighter model + Intact context)**: pick a smaller verified non-uncensored checkpoint (e.g. `qwen4-oq3e`, `qwen4-3bit-text`, `qwen4-oq2.5e`, and future `<= 16 GB` architectures in `v0.2`) to preserve a long, untouched exact KV window.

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
- **Dual key-layout support (PR #2 & PR #8)**: supports both sharded HF/`mlx-vlm` PLE tables (`ngram_embedding.shards.0..127`, used by `Swift-Qwen4`, `oQ4e-mtp`, `oQ3e-mtp`, `oQ2.5e-mtp`) and per-head `mlx-lm` PLE tables (`ngram_embedding.0..15`, pre-fused `input_mix_weight_down`, and pre-folded norms used by `mlx-community/Qwen4-35B-A3B-3bit-text`, `4bit-text`, `3bit`).

### 3.2 Hardware Memory Profiles

| Mac Unified RAM | Choice 1 (Default / Exact) | Choice 2 (Higher Precision or Extended `v0.2`) | Choice 3 (Speed / Intact Context) |
| :--- | :--- | :--- | :--- |
| **`96+ GB`** (`studio`) | `Swift-Qwen4` 8-bit (`oQ8e`), PLE RAM, `500K-1M` exact (`~59-64 GiB`) | `Swift-Qwen4` 6-bit, PLE RAM, `500K-1M` exact (`~45-52 GiB`) | `Swift-Qwen4` 4-bit, PLE RAM, peak tok/s (`~33-43 GiB`) |
| **`64 GB`** (`full`) | `Swift-Qwen4` 4-bit, PLE RAM, `500K-1M` exact (`~33-43 GiB`) | `Swift-Qwen4` 6-bit + PLE `mmap`, `500K-1M` exact (`~30-37 GiB`) | `Swift-Qwen4` 8-bit + PLE `mmap`, `256K-512K` exact (`~37-43 GiB`) |
| **`48 GB`** (`high`) | `Swift-Qwen4` 4-bit + PLE `mmap`, `500K-1M` exact (`~22-29 GiB`) | `Swift-Qwen4` 6-bit + PLE `mmap`, `128K-256K` exact (`~30-33 GiB`) | `Swift-Qwen4` 4-bit, PLE RAM (`~32-34 GiB`), `64K-128K` zero SSD |
| **`32-36 GB`** (`balanced`) | `Swift-Qwen4` 4-bit + PLE `mmap`, `64K-128K` exact (`~21-24 GiB`) | `Swift-Qwen4` 4-bit + opt-in KV reduction (`256K-512K`, `v0.2`) | `qwen4-oq3e` + PLE `mmap`, `256K-1M` intact (`~17-24 GiB`) |
| **`24 GB`** (`compact`) | `qwen4-3bit-text` + PLE `mmap`, `32K-64K` exact (`~14.8 GiB`) | `qwen4-oq2.5e` + PLE `mmap`, `64K-128K` + MTP (`~14.5 GiB`) | Smaller `8-12 GB` native models (`v0.2`) |
| **`< 24 GB`** (`edge`, `v0.2`/`v0.3`) | Dedicated `4-10 GB` architectures (smaller `Qwen4`, `Inkling-2-Mini`, `Bonsai 2.5`) | Opt-in KV reduction for longer sessions | Tighter sub-10B quantized models + intact context |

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
