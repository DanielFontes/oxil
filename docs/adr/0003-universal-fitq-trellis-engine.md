# ADR 0003: Universal FITQ Trellis Engine (`oQh v2` + Native `.fitq`) with Fused `DFlash2` `L=8` Metal Verification

- **Status**: Accepted (Implementation in progress across PR A -> PR D)
- **Date**: 2026-12-15
- **Related**: [ADR 0002 (PLE mmap Offload & Hardware Profiles)](./0002-ple-mmap-offload-and-hardware-profiles.md)

---

## 1. Context & Problem Statement

Standard affine MLX quantization (`oQe` / `3-bit` / `4-bit`) leaves a wide quality gap below 4 bits per weight on `Qwen4-35B-A3B`:
- At `~14 GiB` resident RAM (`PLE mmap`), affine `oQ2.5e` suffers `Code KL = 0.0438` and `Aya KL = 0.469`.
- At `~17 GiB` resident RAM (`PLE mmap`), affine `oQ3e` still lags 4-bit `oQ4e` (`Code KL = 0.0179` vs `0.00963`).

Trellis-coded quantization with Hadamard incoherence processing (**QTIP**, NeurIPS 2024; **FITQ v1.0**, `Morrowmake/fitq`, CC-BY-4.0 / Apache-2.0) eliminates lookup tables by decoding 4 weights per step with branchless 32-bit multiply/shift-add instructions. On `Qwen4-35B-A3B` checkpoints:
- **`oQ2.5h-mtp` (`~14.0 GiB` with `PLE mmap`)**: `Code KL = 0.0159` (`-64%` vs `oQ2.5e`, beating affine `oQ3e` while saving `~3.3 GiB`).
- **`oQ3h-mtp` (`~16.9 GiB` with `PLE mmap`)**: `Code KL = 0.00912` (`-49%` vs `oQ3e`, beating 4-bit `oQ4e` while saving `~4.4 GiB`).
- **Native `.fitq` (`aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`)**: `39.96 GB` total, of which `20.80 GB` is an `int8row` PLE table that can be mmap'd directly inside `model.fitq` (`~17.8 GiB` resident RAM).

At the tile math level (`t2, t2p5, t3, t3p5, t4, t5, t6`, constants `SYAV_K`, `STEP_K0/K1`, `CENTRE`, `UNIT`, LSB-first sign bits, Sylvester Hadamard `V W U^T`), **`oQh v2` and native `.fitq` are 100% identical**. They differ only in container framing, on-disk tile ordering (`oQh v2` is pre-repacked; `.fitq` is canonical tile-major), Hadamard generality (`rot_in=1..4096`, `rot_out=1..128`), and per-expert MoE heterogeneity.

---

## 2. Strategic Decision (3 Differentiating Pillars)

1. **Universal Open Trellis Engine (Zero Vendor Lock-In)**:
   - Build ONE shared Rust + clean-room Metal FITQ engine supporting BOTH `oQh v2` (`.safetensors`) and native `.fitq` containers.
   - Explicitly reject legacy `oQh v1` (`omlx_oqh.version != 2` or `.oqh_signs` keys) with an actionable error instead of silently loading packed `U32` words as dense weights.
2. **Fused `DFlash2` `L=1..8` Single-Pass Metal Engine (Bit-Exact Parity)**:
   - Decouple input Hadamard rotation (`op_fitq_rotate_in`) once per input group so `op_trellis_qmv` runs `L = 1..8` in a **single weight pass** (`50-58` regs/thread, `4.0 KB` TG SRAM, zero `fill(0)`, zero `seq_cst` atomics).
   - Guarantee **0-ULP bit-exact `L=8 == L=1` parity** via deterministic 2-stage split-K with split count `S(N, K)` independent of `L`.
   - Deduplicate up to `64` routed MoE `(tok, slot, expert)` pairs in SRAM and read the shared expert once across all `L` tokens (`~1.71x` less DRAM traffic at `L=8`), supporting both homogeneous `oQh v2` and heterogeneous per-expert `.fitq` codes, while keeping `[:1]` views to prevent MLX's 50 MB command-buffer flushes.
   - Keep prefill `op_trellis_gemm` TG SRAM at exact `16,384 B` (`16.0 KB`) to preserve 2 TG/core residency on Apple M1-M4, and pass dimensions dynamically (`~20-30` total Metal PSOs instead of 200-400+ per-shape JIT compiles).
3. **Full OXIL Stack Integration & Opt-In Policy**:
   - Combine FITQ/oQh with `PLE mmap` (affine 4-bit `gs=32` on `oQh v2`; direct `int8row` mmap inside `model.fitq`), `DFlash2`, `TQ4` 1M exact KV, and `HYPIC` SSD caching (keyed with weight digest so in-place checkpoint updates never poison cached prefixes).
   - Guard `PleBacking::Mmap` against silent OOM on unquantized BF16 PLE checkpoints (such as `-ngram-mtp` 41 GB PLE).
   - **Opt-In Recommendation Rule**: Standard MLX affine checkpoints remain Choice 1 defaults across all hardware profiles. Trellis presets (`qwen4-oq3h`, `qwen4-oq2.5h`, `qwen4-fitq-4bpw`) are recommended transparently as opt-in upgrades and never forced on upgrade.

---

## 3. Safe Fusion & Architecture Invariants

- **Never double-repack `oQh v2`**: `tq_words` is already stored in kernel tile-group order on disk; only canonical `.fitq` `streams` are repacked streaming tile-row by tile-row at load time.
- **Trellis row-fusion guard (`weights_fuse.rs`)**: Two `TrellisLinear` matrices may be concatenated along `axis = 0` ONLY when `(code, in_features, rot_in, rot_out, has_osign, blake3(isign))` match AND every component satisfies `out_features % rot_out == 0 && out_features % 16 == 0`. This fuses `self_attn.{q,k,v,index_qk}` and `linear_attn.{in_proj_qkv,in_proj_z}` into single launches while preventing silent corruption on `ple.{key_proj,value_proj}` (whose `tq_isign` vectors differ in `oQh v2`).
- **Pre-fused MoE projections**: `SparseMoeLayer::load` probes `switch_mlp.gate_up_proj` and `shared_expert.gate_up_proj` before falling back to split `gate_proj` + `up_proj`.
- **Warmup coverage**: Boot shader warmup must cover every distinct `(TrellisCode, rot_in, rot_out)` present in the loaded model, not just layers `{0, 1, 3}`.

---

## 4. Phased Delivery & Verification Gates

```text
+------+------------------------------------------+------------------------------------------------+
| PR   | Scope                                    | Mandatory Gate Before Merge                    |
+------+------------------------------------------+------------------------------------------------+
| PR A | NOTICE, ADR 0003, pure-Rust FITQ v1.0    | 19/19 FORMAT.md §6.8 vectors, 3/3 golden .fitq |
|      | codec/rotation/container, oQh v2 loader, | files vs EXPECTED.json, §11.1 negative suite,  |
|      | oQh v1 refusal, safe weights_fuse, PLE   | oQh v1/v2 & fusion unit tests, clippy/limits   |
|      | anti-OOM guard                           |                                                |
+------+------------------------------------------+------------------------------------------------+
| PR B | Clean-room C++/Metal FITQ kernels        | GPU vs CPU parity (all 7 codes + plain8 + MoE),|
|      | (L=1..8 QMV, MoE, 16 KB GEMM, rot/repack)| 0-ULP L=8 == L=1, live oQ3h/oQ2.5h HumanEval + |
|      | + Qwen4 warmup & HYPIC digest keying     | PLE mmap == ram + exact RSS                    |
+------+------------------------------------------+------------------------------------------------+
| PR C | CLI discovery, models list/doctor badges,| All Choice 1 defaults remain affine MLX, ban   |
|      | opt-in presets & Memory Advisor footer   | test on -ngram-mtp & uncensored, CLI tests     |
+------+------------------------------------------+------------------------------------------------+
| PR D | Native .fitq Qwen4 loader + int8row PLE  | Live aktor-lab FITQ-4.00bpw + DFlash2 L=8==L=1 |
|      | mmap + heterogeneous per-expert MoE      | + ~17.8 GiB RSS + TQ4 128K + HYPIC             |
+------+------------------------------------------+------------------------------------------------+
```

### Thermal-Safe Benchmark Policy
Numerical correctness, golden conformance, `L=8 == L=1` greedy parity, `PLE mmap == ram`, HumanEval pass@1, and exact RAM RSS are thermal-invariant and verified per PR. Headline `tok/s` tables for `README.md` or release notes are published only from a clean, unthrottled thermal benchmark pass.

### Explicit Non-Goals (Kill-List for v0.1.7)
- No `oQh v1` (legacy rotated affine) support.
- No FITQ encoder/quantizer (`oxil` is an inference engine).
- No M5-only NAX Metal 4 shaders until testable on M5 hardware (keep clean dispatch hook only).
- No standalone `drafter.fitq` target loader in PR A-D (existing `RadixArk/Qwen4-35B-A3B-Dflash2` runs natively on both `oQh v2` and `.fitq` targets).
