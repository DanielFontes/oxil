# OXIL v0.3.0 Architecture Design: Native Zero-Copy GGUF v3 & GSQ-RCO Support

- **Date:** 2026-12-26
- **Branch:** `feat/gguf-v3-gsq-rco`
- **Target Releases:** `v0.3.0a` (Phase 1 core + standard GGML formats) -> `v0.3.0` (Phase 2 full I-Quants + `mmproj` / `mtp` GGUF)
- **Flagship Reference Checkpoints:** `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, plus `mmproj-*.gguf` and `mtp-*.gguf`)

---

## 1. Goals & Non-Negotiable Guarantees

1. **Zero quality loss (`0.00%` drift vs `llama.cpp`)**: OXIL reads standard GGUF v3 tensor payloads directly via zero-copy `mmap` and executes bit-exact GGML block dequantization in Metal (`max_abs_err < 1e-4` per kernel, cosine logit similarity `> 0.9995` and greedy token match against `/opt/homebrew/bin/llama-cli`).
2. **Peak Apple Silicon throughput (M1 through M5)**: Hybrid execution combining zero-copy fused GGML decode/MoE kernels with chunked GPU dequant-to-BF16 prefill tiles feeding existing `BF16` / `NAX` MMA shaders.
3. **Shared, engine-agnostic core**: All GGUF parsing, GGML metadata, CPU reference dequantizers, and Metal GGML ops live in shared modules reusable across `mistral5` (Phase 1+2), `univ` (`Llama`, `Qwen3`, `Gemma 3/4`, `Muse Glimmer`), and `qwen4`.
4. **Strict code hygiene**: Every created or modified source file remains `<= 800` lines (`./scripts/check_line_limits.sh`), passes `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and C++ `ASan+UBSan` + `TSan` control-plane sanitizers.

---

## 2. Module Layout & Data Flow

```text
oxil-cli / oxil-server
  ├── Direct `.gguf` file, multi-shard `-00001-of-0000N.gguf`, or directory detection
  └── `oxil models pull <repo>:<QUANT>` (e.g. ISTA-DASLab/...:IQ3_XXS)
         │
         ▼
crates/oxil-models/src/gguf/          (Shared pure-Rust zero-copy GGUF v3 core)
  ├── mod.rs            : Public API, multi-shard GgufCatalog, fast header audit (< 5 ms)
  ├── reader.rs         : GGUF v3 binary header/KV/tensor parser over `MmapFile`
  ├── ggml_types.rs     : GGML type IDs, block sizes, byte strides, alignment checks
  ├── tokenizer.rs      : Embedded GGUF tokenizer + chat_template extractor
  └── dequant_ref.rs    : Exact CPU reference dequantizers (Q8_0, Q4_K, Q6_K, IQ4_XS,
                          IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M)
         │
         ├──► crates/oxil-models/src/mistral5/builder_gguf.rs   (Phase 1+2 vertical slice)
         └──► crates/oxil-models/src/univ/loader_gguf.rs        (Future Universal adapter)
         │
         ▼
crates/oxil-metal/cpp/shaders/ggml/   (Shared model-agnostic Metal 3 & Metal 4 ops)
  ├── ggml_tables.hpp   : Constant/threadgroup-SRAM LUT grids (IQ4_NL, IQ3, IQ2, IQ1)
  ├── ggml_dequant.hpp  : Inline per-block GGML dequantization primitives
  ├── ggml_gemv.hpp     : Zero-copy decode GEMV (`T=1..4`) + `lm_head` argmax/logits
  ├── ggml_tile.hpp     : Chunked GPU dequant-tile -> reusable BF16 scratch (`T>=16`)
  └── mistral5_moe_ggml.hpp : Fused top-10 MoE over contiguous 3D stacked `*_exps`
```

---

## 3. Three Core Architectural Optimizations

1. **CPU `mmap` lookup for `token_embd.weight` (`1.61 GiB` GPU working-set savings)**
   - In `NemoChonk` GGUFs, `token_embd.weight` (`262,144 x 3,072` `BF16` = `1.61 GiB`) is a pure 1-row lookup (`6 KB/token`), never a matrix multiplication.
   - Reading embedding rows directly from the CPU `mmap` instead of pinning `1.61 GiB` inside the Metal `MTLResidencySet` saves `1.61 GiB` of GPU working set on 36/48/64 GB Macs (matching `llama.cpp` behavior) at `~0.002 ms/token`.
2. **`threadgroup` SRAM caching for `IQ2`/`IQ3` codebook LUTs**
   - `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` rely on `1 KB–4 KB` lookup grids. Loading the active grid once per threadgroup into `threadgroup` SRAM eliminates simdgroup bank/constant-cache serialization during random lane indexing (`+20%` to `+45%` faster decode/MoE on M1–M5).
   - Routed MoE (`ffn_up_exps` + `ffn_down_exps`, `top-10` of `512` experts) accounts for `~85%` of weight bytes read per token and runs via a dedicated fused threadgroup-LUT MoE kernel supporting independent `ggml_w1_type` and `ggml_w2_type` per block (required by RCO per-tensor mixed precision).
3. **Hybrid Decode + Prefill Execution**
   - **Zero-copy `M5MappedShard` mapping**: Single `.gguf` files up to 60+ GB are mapped in 2 GiB `newBufferWithBytesNoCopy` windows + straddle views at offset `0` (page-aligned, handling GGUF's 32-byte tensor alignment natively with zero extra RAM).
   - **Decode (`T = 1..4`)**: Direct zero-copy fused `oxil_ggml_gemv` & `oxil_m5_moe_ggml`.
   - **Prefill (`T >= 16`)**: Chunked GPU `oxil_ggml_dequant_tile` into a single reusable `16–32 MiB` `BF16` scratch buffer followed by existing `BF16` / `NAX` MMA GEMM kernels.

---

## 4. NemoChonk GGUF Layout Details Handled Explicitly

- **Per-tensor mixed precision (`GSQ-RCO`)**: `M5GpuLinear` uses `format = 5` (`GGML`) with `meta = ggml_type_id`; `M5GpuBlock` uses `expert_format = 3` (`GGML`) with independent `ggml_w1_type` and `ggml_w2_type` per block and contiguous 3D expert stride (`blk.N.ffn_{up,down}_exps.weight`).
- **Fused `blk.N.ssm_conv1d.weight` (`F32`)**: Split cleanly at load into `gdp_q_conv`, `gdp_k_conv`, `gdp_v_conv` views/buffers (tiny `KB`-scale buffers).
- **Small `F32` linear tensors** (`blk.N.ffn_gate_inp.weight`, `blk.N.indexer.proj.weight`): Handled natively without quality loss (`< 2 MiB` total).
- **Fast header audit (`< 5 ms`)**: Before mapping GPU buffers, `GgufCatalog::audit_supported()` checks every tensor's `ggml_type` and total GPU residency budget, returning an actionable error listing any unsupported tensor types rather than failing mid-inference.
- **Self-contained UX & Companions**:
  - Phase 1 (`v0.3.0a`): Direct `.gguf` file or folder input, embedded GGUF config + tokenizer + chat template, `oxil models pull <repo>:<QUANT>`, standard GGML formats (`Q8_0`, `Q4_K`, `Q6_K`, `IQ4_XS`) + first full end-to-end verification.
  - Phase 2 (`v0.3.0`): Complete `GSQ-RCO` I-Quants (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`) + automatic sibling discovery for `mmproj-*.gguf` (vision) and `mtp-*.gguf` (MXFP4 speculative draft).

---

## 5. Triple-Barrier Verification Plan

1. **Barrier 1 (Unit & Sanitizer Bit-Exactness)**: Every supported GGML type verified CPU `dequant_ref` vs Metal GPU (`GEMV T=1/4`, `MoE top-10`, `dequant_tile T=64`) with `max_abs_err < 1e-4`, plus `ASan+UBSan`, `TSan`, `cargo clippy -D warnings`, and `cargo test --workspace`.
2. **Barrier 2 (End-to-End Logit Parity vs `llama.cpp`)**: Run the exact same real `.gguf` checkpoint (`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` / `IQ2_S.gguf`) on M1 Max 64 GB in both OXIL and `/opt/homebrew/bin/llama-cli`: verify greedy top-1 agreement, logit cosine similarity `> 0.9995`, and `0` `U+FFFD` over `500+` generated tokens.
3. **Barrier 3 (Head-to-Head Benchmark)**: `oxil bench --eval` (`4/4` PASS, `0.0 MB` swap, `0` GPU stalls) alongside `/opt/homebrew/bin/llama-bench` on the identical `.gguf` file.
