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

Use the default GPU optimizations on both sides. Each input has 512 tokens:
the start of `hot_pool.rs`, the start of `docs/ARCHITECTURE.md`, and a
deterministic synthetic sequence. For each input the same engine performs
two warmups, then GPU, hybrid, hybrid, GPU. Every pass starts at position
zero and records DFlash2 taps. The rate is `1024 / total measured seconds`
per backend and input. Timings include packing, synchronization and joining
the results. ANE setup and model loading are separate. ANE time overlaps
GPU execution and must not be added to wall time.

The comparison evaluates all FP32 next-token logits against GPU execution
on the same prefix. Any nonfinite KL, absolute KL over `1e-6`, or change in
greedy token fails the test, including during warmup. The benchmark resets
the slot and returns no logits or reusable KV to the caller. A pass at one
position makes no guarantee about later tokens, long contexts or sampling.

## SpeedD3 Balanced results

M1 Max 32 GPU cores, 64 GB, macOS 15.8.4, Q4 DFlash2, release build.
The installed vectorized Metal path is the reference.

| Input | GPU tok/s | Hybrid tok/s | Change | KL | Greedy match |
|---|---:|---:|---:|---:|---|
| Rust | 107.0 | 113.6 | +6.2% | 3.14e-7 | yes |
| Architecture documentation | 102.8 | 111.7 | +8.6% | 3.45e-5 | yes |
| Synthetic | 105.1 | 111.4 | +6.0% | 3.71e-3 | yes |

The explicit test fails on the last two inputs. The GPU repeat produced
KL zero in all three cases. These are warm single-chunk measurements;
setup took an additional 83–283 ms. The hybrid path remains benchmark-only.

## Implementation

The GPU computes the gate, the first 15,872 up-projection channels and the
down projection. Each of the 52 FFNs sends the remaining 4,096 up channels
to one reusable dynamic FP16 ANE matrix multiplication. Metal unpacks the
affine weights into IOSurfaces and scales the activations. Metal submits
the independent projections before the synchronous ANE evaluation. After
both devices finish, a Metal kernel restores scale and rounds to BF16 in
the corresponding columns before the normal gated activation. This keeps
the quantized checkpoint intact but can change rounding relative to FP32
GPU accumulation. Model data stays in memory; the compiler stages a MIL
graph containing shapes and operators in the macOS temporary directory.

Background: [HeteroLLM](https://arxiv.org/abs/2501.14794v1) and
[Fast On-device LLM Inference with NPUs](https://arxiv.org/abs/2407.05858).
Implementation references: [Splash's FFN partition](https://github.com/timlikesai/splash-m1/blob/apple7-m1-1.5/runtime/ops/AneFfn.hpp)
and [dynamic ANE matmul](https://github.com/maderix/ANE/blob/main/training/test_dynamic_matmul.m).
