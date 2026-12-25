# SpeedD3 GPU / Neural Engine prefill experiment

The comparison is isolated from server inference. It uses private macOS
interfaces and was built for the M1 Max (Apple7), Metal 3, macOS 15.8.4.
Compilation, port layout or execution failures abort the trial. A new macOS
version requires revalidation.

## Reproduce

Stop other model processes first. On a 64 GB Mac the test needs exclusive
access to the model memory budget. From the repository root:

```sh
export GLIMMER_MODEL="$HOME/models/Muse-Glimmer-1.5-30B-Uncensored-SpeedD3-Balanced-VL-MLX"
export GLIMMER_DRAFT="$HOME/models/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"
MACOSX_DEPLOYMENT_TARGET=15.0 cargo test --release -p oxil-models --lib \
    glimmer_compare_ane -- --ignored --nocapture
```

The default `checked` trial replays every offloaded column on the GPU. Set
`GLIMMER_ANE_VARIANT=scaled` for an independent test of FP16 scaling alone.
Both use the same GPU baseline and the same KL and greedy thresholds.
Each input has 512 tokens:
the start of `hot_pool.rs`, the start of `docs/ARCHITECTURE.md`, and a
deterministic synthetic sequence. For each input the same engine performs
two warmups, then GPU, hybrid, hybrid, GPU. Every pass starts at position
zero and records DFlash2 taps. The rate is `1024 / total measured seconds`
per backend and input. Timings include packing, synchronization and joining
the results. ANE setup and model loading are separate. ANE time overlaps
GPU execution and must not be added to wall time.

The comparison evaluates all FP32 next-token logits against GPU execution
on the same prefix. Any nonfinite KL, absolute KL over `1e-6`, or change in
greedy token fails the test, including during warmup. Nonfinite ANE outputs
fail both variants. The checked variant and repeated GPU runs also require
byte-identical FP32 logit arrays. The benchmark resets
the slot and returns no logits or reusable KV to the caller. A pass at one
position makes no guarantee about later tokens, long contexts or sampling.

## SpeedD3 Balanced: precision experiment

M1 Max 32 GPU cores, 64 GB, macOS 15.8.4, Q4 DFlash2, release build.
The installed vectorized Metal path is the reference.

| Input | Original KL | Scaled KL | Corrected BF16 values | Checked KL | GPU tok/s | Checked tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 3.14e-7 | 6.35e-7 | 3.96% | 0 | 112.2 | 112.4 |
| Architecture documentation | 3.45e-5 | 1.40e-4 | 3.98% | 0 | 113.0 | 112.9 |
| Synthetic | 3.71e-3 | 4.21e-3 | 3.96% | 0 | 107.1 | 108.9 |

Original KL refers to commit `708e71e`. Scaling alone still fails on two
inputs. All three next-token argmaxes matched in each variant. With correction,
all logits matched byte for byte. The throughput columns are from the same
warmed GPU–checked–checked–GPU run; setup added 115–294 ms. There is no
consistent speed advantage. This remains a diagnostic experiment.

## Implementation

The GPU computes the gate, the first 15,872 up-projection channels and the
down projection. Each of the 52 FFNs sends the remaining 4,096 up channels
to one reusable dynamic FP16 ANE matrix multiplication. Metal unpacks the
affine weights into IOSurfaces and scales the activations. Metal submits
the independent projections before the synchronous ANE evaluation. After
both devices finish, a Metal kernel restores scale and rounds to BF16 in
the corresponding columns before the normal gated activation. The scaled
variant matches Metal's 64× affine weight scale and divides the prescaled
activations by 64 to keep headroom. The checked variant also runs the
original packed-weight Metal kernel over all 4,096 columns with FP32
accumulators. It compares all 109,051,904 BF16 outputs across 52 layers
and substitutes the GPU value wherever the bits differ. The correction
percentage measures substitutions, not the share of GPU work. This keeps
the quantized checkpoint intact but can change rounding relative to FP32
GPU accumulation. Model data stays in memory; the compiler stages a MIL
graph containing shapes and operators in the macOS temporary directory.

Background: [Mixed Precision Training](https://arxiv.org/abs/1710.03740)
for power-of-two scaling, [HeteroLLM](https://arxiv.org/abs/2501.14794v1) and
[Fast On-device LLM Inference with NPUs](https://arxiv.org/abs/2407.05858).
Implementation references: [Splash's FFN partition](https://github.com/timlikesai/splash-m1/blob/apple7-m1-1.5/runtime/ops/AneFfn.hpp)
and [dynamic ANE matmul](https://github.com/maderix/ANE/blob/main/training/test_dynamic_matmul.m).
