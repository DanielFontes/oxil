# Muse Glimmer: experimental Direct Metal paths

These are independent Oxil adaptations of the [oMLX experiments at
4d5ce10](https://github.com/markovnikov314/omlx-muse-glimmer-optimized-kernels/tree/4d5ce10).
This fork enables all compatible optimizations by default. Diagnostic replay
stays off. Set a switch to `0` in the **Oxil server environment** before
launch to disable a path. Unset it to restore the default. A value of `1`
allows a path but never bypasses hardware or shape checks. No checkpoint
conversion is required. End-to-end performance and parity are unverified.

## Integration with v0.2.5

Solo greedy decoding without a presence penalty uses upstream's adaptive
tree, suffix lookup and GPU draft-ahead pipeline. Sampling and presence
penalties use the fork's verifier described below. Diagnostic replay,
disabling tree, adaptive width or predrafting, and setting `OXIL_UNIV_TREE_MIN_CHAIN`
also select this verifier for greedy Glimmer requests. Both paths use the
upstream attention masks and KV commit kernels. Continuous batching uses
the upstream scheduler and speculative batch implementation.

`OXIL_UNIV_GLIMMER_OPTS=0` restores upstream decoding, including upstream's
own Q4 grouping, SwiGLU, speculation and sampling. The individual switches
below control fork additions. Upstream provides `OXIL_UNIV_NO_MULTI4=1`
and `OXIL_UNIV_NO_DRAFT_AHEAD=1` for its own grouping and draft-ahead paths.

Completed Universal OpenAI and Anthropic requests now contribute to
`oxil stats` through the configured cache directory's `telemetry.jsonl`.
Rows include timing, token counts, memory and speculation metrics. Prompt
text, token IDs, generated text and tool arguments are excluded.

## Comparing against the baseline

Build with `MACOSX_DEPLOYMENT_TARGET=15.0 make release`. Stop the previous
server before switching builds. Run these commands separately with the same
model and launch options, finishing each measurement before the next restart:

```sh
OXIL_UNIV_GLIMMER_OPTS=0 ./target/release/oxil restart  # baseline
./target/release/oxil restart                           # fork defaults
OXIL_UNIV_GROUP=0 ./target/release/oxil restart         # isolate grouping
OXIL_UNIV_DFLASH_CHECK=1 ./target/release/oxil restart  # diagnostic only
```

Use the same Glimmer target, DFlash2 companion, KV format, prompt and sampling
settings for the baseline and the experiment. Start a fresh session after
each restart. These examples assume no exported overrides from earlier tests.
An already running server cannot inherit changes from your shell.

## Switches

The [experimental Splash M1 prefill](GLIMMER_ANE_TRIAL.md) is off by default.
`oxil restart --splash-m1` requests calibration of the complete W8A8 FFN
split. The fastest candidate meeting both RMS limits is eligible. Approximate
prefill can change generated tokens. Restart without the flag for GPU-only execution.
The vectorized GPU kernel is independent of this switch.

| Variable | Scope |
|---|---|
| `OXIL_UNIV_GLIMMER_OPTS` | Master switch. `0` disables every optimization below, even when individually enabled. Diagnostic replay is independent. |
| `OXIL_UNIV_PREFILL_VEC` | On Apple7, load eight prescaled FP16 activations per lane in the 64×64 QGEMM kernel. Requires a 6,656-wide Universal projection, group size 64, Q4/Q6/Q8, at least 128 rows, complete tiles and 16-byte input alignment. Set to `0` to use the original kernel. |
| `OXIL_UNIV_DFLASH_ADAPTIVE` | Solo Glimmer requests. Start at the native ceiling, count accepted proposals excluding the anchor over eight full steps, shrink below 40%, grow at 75%. A valid `OXIL_UNIV_DFLASH_BLOCK` wins. |
| `OXIL_UNIV_DFLASH_TREE` | Build and verify a GPU tree with 4–16 rows including the anchor. Requires the 16-candidate selector, head dimension 128, 16 query heads per KV head and windows at least as large as the block. Includes GPU compaction of accepted paths. |
| `OXIL_UNIV_DFLASH_PREDRAFT` | Overlap the next GPU draft with CPU token decoding, routing and stream delivery in solo generation. |
| `OXIL_UNIV_DFLASH_JOIN_KV` | Project the committed context and next draft together per layer for aligned affine 4/6/8-bit K/V weights. Only committed rows enter the ring. |
| `OXIL_UNIV_LONG_ATTN` | From 8,192 prefix tokens, use 32/64-query tiles for compatible linear verification blocks of at least four rows (GQA 16, head dimension 128). Branched GQA 16 verification uses one query token per 16-query tile to preserve linear reduction order. |
| `OXIL_UNIV_DFLASH_SPARSE` | For sampled verification without presence penalty, collect candidate IDs on GPU. Restore vocabulary order before applying Rust's usual filters. Fall back to dense logits on empty or overflowing rows (capacity 1,023 per row). |
| `OXIL_UNIV_GROUP` | Group target Q/K/V/attention gate, draft Q/K/V and draft context K/V in one dispatch per compatible group. |
| `OXIL_UNIV_SWIGLU` | Pair gate and up inside one tile, round each projection to BF16, apply SiLU and multiply before writing the result. |
| `OXIL_UNIV_Q4_GROUP`, `OXIL_UNIV_Q4_SWIGLU` | Legacy Q4-only controls. Setting either to `0` disables that Q4 path, including in a Q4 drafter paired with a Q6 or Q8 target. |
| `OXIL_UNIV_DFLASH_CHECK` | Off by default. Set to `1` for expensive diagnostic replay of each solo verification block. Compare FP32 logits against unfused linear target execution on the same prefix; abort on greedy mismatch, nonfinite KL, absolute KL above `1e-6`, or missing sampling candidates. |

## Mid-edit cache and validation

Universal Glimmer reuses causal prefixes. The benchmark named HYPIC Mid-Edit
changes the first function, so later code has different attention inputs even
when its text is unchanged. The Qwen4 GDN/QSA stitcher does not apply here.
For a 2,048-token sliding window with a 4,096-entry ring, once wrapped, at
most 2,048 tokens can be discarded safely. A larger rewind requires another
slot with an intact prefix or recomputation.

The tree layout follows tree attention in Medusa (arXiv:2401.10774).
In a 16-query tile for a single token, the MMA kernel gathers the ancestors
in depth order and uses the linear path length for split boundaries. This
keeps sibling positions from changing floating-point reduction order.

With the server stopped and `GLIMMER_MODEL` and `GLIMMER_DRAFT` pointing
to local model directories, run `cargo test -p oxil-models --lib
glimmer_prefix_and_branch_parity -- --ignored --nocapture`. This compares
finite FP32 logits for a branched path against a linear replay of equal width.
When comparing different block widths, check greedy output separately:
width changes can select different numerical kernels.

## Apple7 prefill

The vector kernel follows the tiled GEMM approach in Volkov and Demmel,
*Benchmarking GPUs to Tune Dense Linear Algebra* (SC 2008). Each lane copies
two aligned 16-byte vectors into the activation tile instead of four 8-byte
vectors. The tile layout, dequantization, FP32 accumulation order and output
conversion are unchanged. Partial tiles use the original kernel.

On Apple7, stop the server, set `GLIMMER_MODEL` and `GLIMMER_DRAFT`, then run
`cargo test -p oxil-models --lib glimmer_prefill_vector_parity -- --ignored --nocapture`.
Two sequential processes compare BLAKE3 digests of the finite FP32 logit
bytes and greedy token IDs after chunks of 128, 512, 1,024 and 137 tokens.
On other families both processes use the fallback.

On an M1 Max with SpeedD3 Balanced, a warm server ABBA comparison (3,911
prompt tokens, 138 cached, 98 generated, greedy) measured 39.14 and 40.16 s
to first token with the switch off, 37.29 and 36.92 s with it on. All four
responses matched. These measurements exclude first-use pipeline compilation.

## Device selection

For the fork verifier, the Metal capability probe determines the default block ceiling (8 on
Apple7/8, up to 16 with native BF16, always capped by the drafter). Adaptive
steps use 4, 8 and the device/model ceiling. The window belongs to the request
and survives a pause for continuous batching. The reported width is the
current policy setting before clipping to the remaining token budget.

Grouping and SwiGLU select Q4, Q6 or Q8 from the actual weights in each layer
of the target and drafter independently. All matrices in one fused operation
must agree on bit width, scale format and group size (32/64/128), with aligned
weights and dimensions divisible by 64. Mixed groups use separate projections.
Apple7/8 uses prescaled MMA for 5–8 rows, preserving the existing skinny
kernel for 3–4. Native BF16 MMA covers 3–16 rows. Metal 4 NAX covers 2–16
rows when available. Other shapes keep their usual kernels.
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

For validation, vary one switch at a time with `OXIL_UNIV_DFLASH_CHECK=1`.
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
| Solo decoding | `oxil-models/src/univ/{solo,solo_glimmer,predraft,verify_tests}.rs` | Synthetic cases cover window changes, linear and branched traversal, and sparse versus dense draws. Exercise cancellation and streaming separately. |
| GPU tree and cache | `oxil-metal/cpp/oxil_univ_{tree,slots}.mm`, `shaders/univ_tree.hpp` | Compare continued generation after a noncontiguous path, partial commit, slot switch and ring wrap. |
| Target verification | `oxil-metal/cpp/oxil_univ_{exec,verify}.mm`, `shaders/univ_{ops,attn_prefill}.hpp` | Compare all paths with replay. Check both sides of the 8,192-token threshold and candidate overflow. |
| Projections | `oxil-metal/cpp/oxil_univ_{dflash,fusion,batch}.mm`, `shaders/{univ_fusion,qgemm_m3_fast_q4,qgemm_m4_nax}.hpp` | Compare joined and separate drafts, then grouped projections and SwiGLU individually. Record device and block width. |

Shader paths in this table are relative to `oxil-metal/cpp/`. From the repository
root, compare grouped and SwiGLU output bytes against independent projections
and a separate activation using synthetic tensors:

```sh
clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation \
  scripts/check_glimmer_fusion.mm -o target/check-glimmer-fusion
target/check-glimmer-fusion
```

The M1 Max executed Metal 3.1 and compiled Metal 3.2. Metal 4/NAX compilation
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
