# ADR 0001: Adaptive Dual-Drafter Speculative Decoding (`DFlash2 L=8` + `Lightning MTP k=1`)

- **Status**: Accepted (`v0.1`)
- **Hardware Reference**: Apple M1 Max (64 GB unified memory, 400 GB/s spec / ~326 GB/s practical)
- **Model Pair**: `Qwen4-35B-A3B-Uncensored-oQ4e-mtp` (target + bundled `MTP`) + `RadixArk/Qwen4-35B-A3B-Dflash2` (on-the-fly Q8)
- **Implementation**:
  - Policy & deferred state queue: `crates/oxil-models/src/qwen4/adaptive_policy.rs`
  - Lossless dual-drafter loop (greedy + stochastic): `crates/oxil-models/src/qwen4/adaptive_spec.rs`
  - Dispatch wiring: `crates/oxil-engine/src/decode_dispatch.rs`

## 1. Context

Speculative decoding on Apple Silicon is strictly **DRAM-bandwidth bound** during verification. For `Qwen4-35B-A3B` (MoE, 256 experts, 8 active/token):

- **`DFlash2` (`L = 8`, 7 parallel block-diffusion proposals)**:
  - Reads ~7.2 GB per verify step (~40-52 unique experts + shared dense weights) -> **~52 ms/step** (`draft 5.1 + verify 46.0 + commit 0.9 ms`).
  - Throughput formula: `tok/s ≈ AL / 0.052`.
  - Needs **`AL >= 4.2`** tokens/step to beat `MTP` (`~80 tok/s`).
- **`Lightning MTP` (`k = 1`, `L = 2`, bundled 1-layer native head)**:
  - Reads ~4.0 GB per verify step (~15 unique experts + shared dense weights) -> **~25 ms/step** (`draft 1.8 + verify 23.2 + commit 0.07 ms`).
  - Throughput formula: `tok/s ≈ (1 + acc) / 0.025`, physically capped at `2.0 / 0.025 ≈ 80 tok/s`.

In real coding-agent workloads (e.g. OpenCode), turns alternate sharply between two regimes:

1. **Structured code & test generation** (high token predictability across multi-token spans).
2. **Parallel XML `<tool_call>` bursts & short reasoning** (e.g. 5x `<tool_call><function=read>...` calls in a row).

Controlled A/B measurements on identical OpenCode prompts showed that `RadixArk/Qwen4-35B-A3B-Dflash2` was distilled primarily on chat/code and **under-accepts on Qwen4 XML `<tool_call>` bursts** (`AL = 2.70`), whereas Qwen's bundled `MTP` head was co-trained on native tool-call syntax and hits **100% acceptance**:

```text
┌────────────────────────────────────┬─────────────────────────────┬──────────────────────────────┬────────────────────────┐
│ Workload (M1 Max 64 GB, TQ4)       │ DFlash2 only (L=8, ~52ms)   │ MTP only (k=1, ~25ms)        │ Adaptive Dual-Drafter  │
├────────────────────────────────────┼─────────────────────────────┼──────────────────────────────┼────────────────────────┤
│ 5x parallel read tool_calls (off)  │ 47.59 tok/s (AL = 2.70)     │ 78.81 tok/s (100.0% acc)     │ 78.14 tok/s (+64.2%)   │
│ 5x parallel read tool_calls (high) │ 51.51 tok/s (AL = 2.71)     │ 80.42 tok/s (100.0% acc)     │ 77.59 tok/s (+50.6%)   │
│ Python LRU code (greedy)           │ 91.70 - 99.54 tok/s (AL 5+) │ 77.73 tok/s (94.7% acc)      │ 86.61 tok/s            │
│ Rust code at 24.7K (temp = 0.6)    │ 87.96 tok/s (18K)           │ 55 - 66 tok/s                │ 103.33 tok/s           │
│ Boot RAM (phys_footprint)          │ 34.26 GB                    │ 34.78 GB                     │ 34.76 GB (+0.50 GB)    │
└────────────────────────────────────┴─────────────────────────────┴──────────────────────────────┴────────────────────────┘
```

Choosing **only one** drafter leaves substantial performance on the table:
- `DFlash2`-only regresses by **-38%** on agentic `<tool_call>` turns (which dominate multi-step coding agents).
- `MTP`-only forfeits **+20% to +35%** decode throughput on code generation because `k = 1` cannot emit more than 2 tokens per verify step.

## 2. Decision

Load **both** drafters when `--dflash-dir` is enabled and `--no-mtp` is not set (`34.76 GB` total boot RAM), and route each decode step dynamically via a **zero-overhead deferred-sync state machine**:

```text
                ┌─────────────────────────┐
                │   DFlash2 (L = 8)       │  default on code / post-</think>
                │   ~52 ms/step           │  queues target hiddens [1, keep, HC*H]
                │   87 - 103 tok/s        │  (0.00 ms/step MTP compute)
                └───────────┬─────────────┘
                            │  instant: token == <tool_call> (248058)
                            │  or: dimensionless df_al < mtp_al * (t_df/t_mtp) * ratio
                            │      (4-step / 0.90 in prose, 8-step / 0.80 inside ``` code)
                            │  -> 1 balanced-tree batched flush_mtp()
                            v
                ┌─────────────────────────┐
                │   Lightning MTP (k = 1) │  active on <tool_call> & low-AL prose
                │   ~25 ms/step           │  queues 5-layer taps [1, keep, 5*H]
                │   77 - 80 tok/s         │  (0.00 ms/step DFlash2 compute)
                └───────────┬─────────────┘
                            │  token == </think> (248069) or opening ``` (71093/52451)
                            │  or: exponential backoff 24->48->96->192 MTP steps
                            │      outside <tool_call> (timer reset on <tool_call>)
                            │  -> finalize_after_verify() + 1 balanced-tree flush_dflash()
                            └──────────────────────> back to DFlash2
```

### Key Invariants

1. **Zero per-step overhead on the inactive drafter**:
   - While `DFlash2` is active, `HotMtpState` executes zero GPU kernels; it only keeps lightweight tensor references to accepted target hiddens `[1, keep, HC*H]` and flushes them in a single batched 1-layer prefill (`ingest_prefill_substep`) on switch, chunk cap (`1,024` tokens), or turn end.
   - While `MTP` is active, `DFlashKvRing` executes zero draft projections; it queues the already-tapped `[1, keep, 5*H]` tensors and flushes them in one batched `append_context_hidden` call on switch, cap (`512` tokens), or turn end.
2. **Exact shift-by-1 `HotMtpState` parity across switches**:
   - `HotMtpState` always maintains pairs `(h_{t-1}, tok_t)` with `tail_hidden = h_{last_committed}`. Flushing deferred hiddens before switching to `MTP` hands `tail_hidden` + `[bonus_or_fix]` seamlessly to `mtp.draft_step`, and `finalize_after_verify` restores `tail_hidden` cleanly before switching back to `DFlash2`.
3. **No mid-burst flapping across parallel tool calls**:
   - Resetting `mtp_steps_since_probe = 0` on `in_tool_call || saw_tool_open || saw_tool_close` prevents spurious `DFlash2` probes in the `\n` gap between consecutive `</tool_call>\n<tool_call>` blocks.
4. **100% lossless output parity**:
   - Both drafters verify against the exact target `Qwen4-35B-A3B` logits using exact greedy verification or exact Leviathan rejection sampling (`SparseDist`). Switching drafters cannot alter the output distribution.

## 3. Consequences

- **Pros**:
  - Best-of-both-worlds throughput across every OpenCode phase (`78 tok/s` on 5x `<tool_call>` bursts, `87 - 103 tok/s` on code generation, greedy and `temp = 0.6`).
  - Only `+0.50 GB` RAM over `DFlash2`-only (`mtp.*` weights already reside in the base model checkpoint).
  - Clean fallback preserved: `--no-mtp` runs standalone `DFlash2`; omitting `--dflash-dir` runs standalone `MTP`.
- **Cons / Complexity**:
  - Two draft states (`DFlashKvRing` at `10.44 MB` constant + `HotMtpState` 1-layer TQ4 KV) must be snapshotted/rewound together in `HotSession` checkpoints (already encapsulated in `HotCheckpoint`).

## 4. Sunset Criterion

This dual-drafter policy is an empirical workaround for the current draft training distribution, not a permanent requirement. If a future `DFlash2` checkpoint is distilled on Qwen4 agentic `<tool_call>` XML traces and achieves **`AL >= 4.5`** (`>= 85 tok/s`) on parallel tool-call bursts without hurting coding `AL`, `oxil` can default back to standalone `DFlash2` and reclaim `~0.50 GB` RAM.
