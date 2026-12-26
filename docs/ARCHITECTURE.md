# OXIL Architecture & Metal Engineering Guide

`oxil` ([oxil.dev](https://oxil.dev)) is a low-level Rust + Direct Metal 4 inference engine for Apple Silicon (`Mistral 5 Nano 95B-A7B`, `Qwen4-35B-A3B`, Universal `Muse Glimmer 1.5 30B` / `Qwen3-4B`, and `Cohere Transcribe 2.0 Nano` ASR as of `v0.2.0`). See [Direct Metal 3/4 Engine Notes](DIRECT_METAL_ENGINE.md) for the Metal 4 runtime and [oxil.dev/benchmarks](https://oxil.dev/benchmarks) for live reproducible numbers.

---

## 1. Crate Structure

```text
crates/
├── oxil-metal     Pure Direct Metal 3/4 runtime & shaders (Mistral 5, Universal, Cohere ASR, Qwen4 decode, FITQ GPU)
├── oxil-backend   C++20 cxx bridge over libmlx + 21 hand-written Metal kernel modules
├── oxil-kv        HYPIC-Qwen4 & M5S1 non-prefix KV engines, DriftGuard, Blake3 NVMe SSD LRU store
├── oxil-models    Qwen4, Mistral 5, Universal (Glimmer 1.5 / Qwen3), Cohere ASR, FITQ LDLQ, DFlash2 & MTP
├── oxil-engine    Continuous-batching Metal worker (B=1..32), HotSessionPool, Darwin RAM guard, telemetry
├── oxil-server    Headless Axum HTTP server (OpenAI /v1/chat/completions + Anthropic /v1/messages)
├── oxil-cli       Unified `oxil` CLI (`setup`, `models`, `quantize`, `bench --eval --share/--long`, `launch`)
└── oxil-bench     Reproducible parity, KLD, needle recall, FITQ encoder, and roofline benchmark CLI
```

Every `.rs`, `.cpp`, `.hpp`, and `.metal` source file is CI-gated to `<= 800` lines (`scripts/check_line_limits.sh`, warning above `400`) with `clippy::pedantic` and zero `unwrap()` / `expect()` / `panic!()` in production code.

---

## 2. Three-Tier Context Caching Hierarchy

### Tier 1: 4-Slot LRU `HotSessionPool` (Unified RAM)
- Keeps up to 4 concurrent conversations or sub-agents live in unified memory simultaneously under an auto-scaled RAM budget (`10%` of physical RAM, clamped `[4..32] GiB`, always retaining at least 1 active slot so `~1M` sessions stay hot on 64 GB Macs).
- **4-Checkpoint Rewind Ring**: Each slot stores up to 4 lightweight tensor-handle snapshots (`0` KV copy) for `< 1 ms` in-place `hot_rewind` on `Esc` cancellation or prompt edits.
- **Side-Call Protection & Sub-Agent Fork Guard**: Ephemeral side requests (`<= 2,048` tokens, e.g. title generation) execute as `parked_side` without touching active slots. Sub-agents branching from a shared prefix fork into a fresh slot (`< 1 ms` cross-slot RAM `HotFork` on the Universal Direct Metal 4 engine — including active batch streams — or NVMe SSD `prefix_restore` on Qwen4/Mistral 5) instead of rewinding the parent session.
- **Universal Continuous Batching (`B = 1..32`)**: `UnivSessionManager` + `UnivBatchWorker` run single-CB lockstep Direct Metal 4 batched decoding (`oxil_metal_univ_forward_batch`, 8-bucket Metal 4 residency, ragged per-slot FlashDecoding, `M=3..4` FP32-acc `skinny` Q4 dispatch, heterogeneous sampling + `presence_penalty`, live `<think>` / Glimmer channel routing, instant SSE cancellation) with seamless mid-stream `B=1 (DFlash2) <-> B>=2` promotion/demotion across OpenAI & Anthropic SSE.
- **Per-Turn Token Cache (`TurnTokenCache`)**: BLAKE3-keyed per-turn BPE cache cuts repeated prompt tokenization overhead by `~10x`.

### Tier 2: `HYPIC-Qwen4` Non-Prefix Mid-Context Caching
Hybrid architectures combine recurrent linear attention (`30` `GatedDeltaNet` layers) with full sparse attention (`10` `QSA` layers):
- **Pre-RoPE QSA Keys (`EPIC` `LegoLink`)**: Cached chunks store position-independent Pre-RoPE keys and raw indexer keys; stitching re-applies RoPE at the new global offsets and re-pools aligned index blocks across a coalesced `w = 64` semantic seam.
- **Decay-Sparse Affine GDN State Composition**: Each chunk captures exact recurrent transitions (`M_full = M_seam @ M_body`) only on long half-life heads (`exp(-decay) > threshold`), composing post-edit recurrent states algebraically (`S_out = S_in @ M_active + U_active`).
- **Fail-Closed `DriftGuard`**: Probes early QSA seam KV L2 drift and GDN state drift before committing a stitched suffix, automatically falling back to exact recomputation if drift exceeds calibrated bounds.

### Tier 3: Tiered NVMe SSD LRU Persistence
- Streams `.safetensors` chunk weights asynchronously on a dedicated background I/O thread (`0` wait on the decode critical path) with zero-copy `mmap` hydration and parallel multi-core `Blake3` tamper/integrity verification.
- Enforces strict `--ssd-max-gb` on-disk LRU eviction while preserving active session boundaries.

---

## 3. Long-Context KV Compression & Sparse Attention

- **`Block-H64` `TurboQuant4` (`TQ4`)**: Fuses orthogonal Walsh-Hadamard rotation (`H64`) with Lloyd-Max 4-bit scalar quantization directly in Metal, cutting live KV + QSA index memory to **`6.20 MB / 1K tokens`** (`~6.0 GiB` total for `986K` tokens -> `43.2 GiB` total process RAM on 64 GB Macs).
- **2-Level Admissible `Quest-RoPE` Sparse Attention**: Groups pooled index blocks into 16-block super-pages with exact min/max bounds (`Quest` Cauchy-Schwarz upper bound). Decode and `simdgroup_matrix` MMA prefill stay exact up to `131K` tokens and switch smoothly to sparse super-page selection up to `1,048,576` tokens (`~0.25%` of KV read per token).

---

## 4. Custom Metal Kernels & Apple Silicon Hardware Notes

`crates/oxil-backend/cpp/` implements 21 specialized Metal kernels engineered around Apple Silicon AGX microarchitecture:
- **Weight-Outer `HC L = 1..8` (`kernels_hc.cpp`, `kernels_hc_l8.cpp`)**: Reads Hyper-Connection projection weights once across all `L` speculative tokens with zero register spill (`~26` regs/thread) and vectorized SRAM loads.
- **Fused `MoE v2` (`kernels_moe.cpp`)**: Supports `BF16`, `Q4`, and `Q8` quantized expert projections across mixed checkpoints, leveraging Apple Silicon's 48 MB System-Level Cache (SLC) for implicit expert weight reuse during `L = 8` verification.
- **Multi-Token `GDN` Prep & Verify (`kernels_gdn_verify.cpp`)**: Fuses Conv1D + SiLU + decay/beta prep and executes `L = 1..8` gated delta updates under a single compiled PSO (`steps_in` runtime parameter, avoiding mid-stream JIT stalls).
- **Single-Launch 64-Bin Histogram GPU Top-K (`kernels_sampling.cpp`)**: Tightens logit pruning to the exact `top_k` histogram bin in threadgroup SRAM (with GPU `mx::argpartition` fallback on pathological ties), transferring `~20-80` candidates instead of `248,320` logits even at `temp = 1.0`.
- **Model-Derived Boot Shader Warmup (`warmup.rs`)**: Pre-compiles Metal PSOs against 3 resident layers (`GDN`, `PLE`, `QSA`) + `lm_head` + active drafters + optional `ViT` at startup (`~110-760 ms`), eliminating Request #1 JIT stalls.

Key `libmlx` (`0.32.5–0.33.0`) hardware invariants enforced in tests:
1. Always invoke `mx::fast::gated_delta_update` at native `Hv % 16 == 0` head counts and slice active heads afterward to stay on the fast Metal kernel path.
2. Pass 3D `[N, 1, H]` activations with 1D `[N]` sorted indices to `gather_qmm(..., sorted_indices = true)`.
3. Cast scalar constants (`0.0f`, `1e-6f`) to `input.dtype()` in `bfloat16` GDN/PLE ops to preserve bit-exact numerical parity.
4. Batch GPU evaluations via `EvalBatch` rather than per-layer `eval` calls.

---

## 5. Adaptive Lossless Speculative Decoding

For Muse Glimmer's experimental Direct Metal paths, see [Glimmer optimization switches and parity checks](GLIMMER_OPTIMIZATIONS.md).

- **Dual-Drafter (`DFlash2 L = 8` <-> `Lightning MTP k = 1`)**: See [ADR 0001](adr/0001-adaptive-dual-drafter-dflash2-mtp.md) for the full bandwidth-invariant switching policy and zero-overhead deferred state sync.
- **Adaptive `DFlash2 <-> L = 1` Fallback (`dflash_adaptive_l1.rs`)**: On checkpoints without a bundled `MTP` head (such as `lmstudio-community/Qwen4-35B-A3B-MLX-4bit`), `AdaptivePolicy` drops cleanly to `L = 1` during low-AL prose/`<think>` or `<tool_call>` bursts while deferring `DFlashKvRing` tap updates and re-engaging `DFlash2` on `</think>`, code fences, or exponential backoff.
- **Lossless Guarantee**: Greedy decoding verifies bit-for-bit against target argmax (`129/129` exact under `--kv-quant bf16`; under default `--kv-quant tq4`, normal 1-ULP `M=1` GEMV vs `M>=2` GEMM rounding can cross a 4-bit Lloyd-Max boundary and flip exact `0.0`-margin ties on long runs, so use `--kv-quant bf16` for strict byte-identical greedy spec-vs-AR parity); stochastic decoding (`temp > 0`) uses exact Leviathan rejection sampling (`TVD < 0.005` over `200K` draws).

---

## 6. Native Multimodal Vision & Off-Worker Media Decode

- **Vision Tower (`vision.rs`, `mrope.rs`)**: 27-block `Qwen4VisionTower` (`BF16`) with `smart_resize`, 2D Axial RoPE, and 3D Interleaved `M-RoPE` (`[11, 11, 10]` temporal/height/width sections).
- **Async Off-Worker Decode (`media_predecode.rs`, `media_cache.rs`)**: Image (`PNG`/`JPEG` + macOS `sips`/`ffmpeg` fallback) and `ffmpeg` timestamped video frame extraction run on Tokio's blocking pool (`Semaphore(2)`) before entering the Metal worker, while a `BLAKE3` `MediaCache` skips both CPU decode and ViT on Turn 2+ (`~87 ms` TTFT).
- **Local Security Policy**: Remote `http(s)://` media URLs are rejected; local filesystem/`file://` paths are permitted only on loopback binds (`127.0.0.1` / `::1`) unless `--allow-local-media` is explicitly passed.

---

## 7. Scientific Foundations

- **HYPIC / Non-Prefix Caching**: *EPIC: Position-Independent Context Caching* (`LegoLink` coalesced seam), algebraic affine state composition for linear-attention hybrids.
- **KV Compression**: *TurboQuant* (orthogonal Walsh-Hadamard rotation + Lloyd-Max scalar quantization).
- **Long-Context Sparse Attention**: *Quest* (query-aware admissible min/max super-page bounds with RoPE awareness).
- **Lossless Speculative Decoding**: *Leviathan et al. (2023)* exact rejection sampling, *DFlash2* parallel block-diffusion drafting, and native `MTP` verification.
