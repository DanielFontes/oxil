# Muse Glimmer: experimental Direct Metal paths

These are independent Oxil adaptations of the [oMLX experiments at
4d5ce10](https://github.com/markovnikov314/omlx-muse-glimmer-optimized-kernels/tree/4d5ce10).
All switches default to off. Set them in the **Oxil server environment**
before launch. Unset them or set them to `0` and restart to revert.
No checkpoint conversion is required. Performance and parity are unverified.

## Trying one change

Build the fork with `cargo build --release --bin oxil-server`. Stop any
running model server before starting the new binary. For example, in the
shell that launches `./target/release/oxil-server` with your usual arguments:

```sh
export OXIL_UNIV_DFLASH_TREE=1
export OXIL_UNIV_DFLASH_CHECK=1
```

Use the same Glimmer target, DFlash2 companion, KV format, prompt and sampling
settings for the baseline and the experiment. Start a fresh session after
each restart. To restore the baseline for this example, run
`unset OXIL_UNIV_DFLASH_TREE OXIL_UNIV_DFLASH_CHECK` and restart the server.
An already running server cannot inherit changes from your shell.

## Switches

| Variable (`=1`) | Scope |
|---|---|
| `OXIL_UNIV_DFLASH_ADAPTIVE` | Solo Glimmer requests. Start at the native ceiling, count accepted proposals excluding the anchor over eight full steps, shrink below 40%, grow at 75%. A valid `OXIL_UNIV_DFLASH_BLOCK` wins. |
| `OXIL_UNIV_DFLASH_TREE` | Build and verify a GPU tree with 4–16 rows including the anchor. Requires the 16-candidate selector, head dimension 128, 16 query heads per KV head and windows at least as large as the block. Includes GPU compaction of accepted paths. |
| `OXIL_UNIV_DFLASH_PREDRAFT` | Overlap the next GPU draft with CPU token decoding, routing and stream delivery in solo generation. |
| `OXIL_UNIV_DFLASH_JOIN_KV` | Project the committed context and next draft together per layer for aligned affine 4/6/8-bit K/V weights. Only committed rows enter the ring. |
| `OXIL_UNIV_LONG_ATTN` | From 8,192 prefix tokens, use 32/64-query tiles for compatible verification blocks of at least four rows (GQA 16, head dimension 128). Size long attention splits by GPU core count and KV span. |
| `OXIL_UNIV_DFLASH_SPARSE` | For sampled verification without presence penalty, collect candidate IDs on GPU. Restore vocabulary order before applying Rust's usual filters. Fall back to dense logits on empty or overflowing rows (capacity 1,023 per row). |
| `OXIL_UNIV_Q4_GROUP` | Group target Q/K/V/attention gate, draft Q/K/V and draft context K/V in one dispatch per group. |
| `OXIL_UNIV_Q4_SWIGLU` | Pair gate and up inside one tile, round each projection to BF16, apply SiLU and multiply before writing the result. |
| `OXIL_UNIV_DFLASH_CHECK` | Expensive diagnostic replay of each solo verification block. Compare FP32 logits against unfused linear target execution on the same prefix; abort on greedy mismatch, nonfinite KL, absolute KL above `1e-6`, or missing sampling candidates. |

## Device selection

The existing Metal capability probe determines the block ceiling (8 on
Apple7/8, up to 16 with native BF16, always capped by the drafter). Adaptive
steps use 4, 8 and the device/model ceiling. The window belongs to the request
and survives a pause for continuous batching. The reported width is the
current policy setting before clipping to the remaining token budget.

The two Q4 switches cover compatible gated layers in solo and batch execution
and the companion drafter. They require aligned affine Q4 matrices with
matching scales format, group size 32/64/128 and widths divisible by 64.
Apple7/8 uses prescaled MMA for 5–8 rows, preserving the existing skinny
kernel for 3–4. Native BF16 MMA covers 3–16 rows. Metal 4 NAX covers 2–16
rows when available. Other shapes and 6/8-bit layers keep their usual kernels.
The existing backend already caps wide prefill chunks at 512, combines
normalization with residuals and RoPE with KV writes, and batches tap commit
with the next draft. Its memory-mapped layout and four-SIMD-group NAX
matmul differ from oMLX's packed W4A8 and split-K kernels.

## Verification boundaries

The GPU reserves `floor(2 * width / 3)` primary edges, then expands the
highest cumulative log probability among pending children (two per parent).
`OXIL_UNIV_TREE_MIN_CHAIN` accepts 1–15; reserving all available edges
keeps verification linear. Branching can reduce throughput on predictable text.
Each node has a physical KV row, a logical RoPE depth and an ancestor mask.
The shared prefix needs no dense mask. Rust follows the sampled token, including
corrections matching another child, without an extra acceptance draw.
GPU compaction moves only noncontiguous accepted rows, including taps and
the raw BF16 or TQ4 words across ring wrap. It is integral to tree mode.

Predrafting begins after sampling. One scoped worker can submit one combined
commit and draft while the caller streams the confirmed tokens. Stop strings,
EOS, insufficient budget and pending handoffs disable early submission.
Cancellation or handoff waits for outstanding work and drops unused proposals.
No second model instance is loaded. Joined projection also works in synchronous
mode. Its shared input has at most 32 rows; Apple7/8 uses a 32-row tile above
eight rows. Actual memory traffic and overlap depend on the device and workload.

For validation, use one switch at a time with `OXIL_UNIV_DFLASH_CHECK=1`.
The diagnostic replays each divergent path as a linear chain. It checks local
target rows and candidate coverage; it does not compare drafter logits or
establish whole-session parity. Separately compare greedy output and KV reuse
against all switches off, including TQ4/BF16 wraparound, rejection, stop,
tool streaming, batch transitions and cancellation. Check sampling distributions
across seeds. Disable replay for timing. Run large models sequentially.

## Implementation and test coverage

Paths below are relative to `crates/`. The Rust bridge in `oxil-metal/src/`
passes bounded tree metadata, greedy IDs or sparse row offsets to the sampler.

| Area | Source | What to verify |
|---|---|---|
| Solo decoding | `oxil-models/src/univ/{solo,predraft,verify_tests}.rs` | Synthetic cases cover window changes, linear and branched traversal, and sparse versus dense draws. Exercise cancellation and streaming separately. |
| GPU tree and cache | `oxil-metal/cpp/oxil_univ_{tree,slots}.mm`, `shaders/univ_tree.hpp` | Compare continued generation after a noncontiguous path, partial commit, slot switch and ring wrap. |
| Target verification | `oxil-metal/cpp/oxil_univ_{exec,verify}.mm`, `shaders/univ_{ops,attn_prefill}.hpp` | Compare all paths with replay. Check both sides of the 8,192-token threshold and candidate overflow. |
| Projections | `oxil-metal/cpp/oxil_univ_{dflash,fusion,batch}.mm`, `shaders/{univ_fusion,qgemm_m3_fast_q4,qgemm_m4_nax}.hpp` | Compare joined and separate drafts, then grouped projections and SwiGLU individually. Record device and block width. |

Shader paths in this table are relative to `oxil-metal/cpp/`. The initial
development machine compiled Metal 3.1 and 3.2 sources. Metal 4/NAX compilation
and end-to-end model validation remain open. No speedup is claimed.

## References

Background: [Leviathan et al., speculative sampling](https://arxiv.org/abs/2211.17192),
[SpecInfer, tree verification](https://arxiv.org/abs/2305.09781),
[SpecExec, probability-ranked trees](https://arxiv.org/abs/2406.02532),
[FlashAttention-2, attention work partitioning](https://arxiv.org/abs/2307.08691),
[DeFT, shared-prefix tree attention](https://arxiv.org/abs/2404.00242),
[DISCO, dynamic speculation](https://arxiv.org/abs/2405.04304),
[SwiGLU](https://arxiv.org/abs/2002.05202) and
[Welder, tensor program fusion](https://www.usenix.org/conference/osdi23/presentation/shi).
Window lengths and thresholds are experimental Oxil choices.
