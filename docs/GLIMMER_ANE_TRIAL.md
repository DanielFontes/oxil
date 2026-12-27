# SpeedD3 GPU / Neural Engine prefill experiment

## Opt-in W8A8 FFN prefill

`oxil start --splash-m1`, `oxil restart --splash-m1`, `oxil serve --splash-m1`
and `oxil-server --splash-m1` request the same experimental mode. The switch
is process-local. Restart without it to skip all ANE setup. The default path
never loads AppleNeuralEngine. `OXIL_UNIV_GLIMMER_OPTS=0` also disables the split.

The target is Apple7 Metal 3 with Glimmer 30B, DFlash2, a 256 MiB scratch
arena and affine Q4/Q6/Q8 FFN weights in groups of 64. Only 512-row prefill
blocks qualify. The server uses private Apple APIs, which can change with
macOS. An incompatible model, layout, compiler or ANE evaluation leaves
the GPU responsible for the FFN. Check stderr for `Splash: selected ...`;
zero channels means GPU-only for the rest of the process.

On macOS 26 and later, an M1 can default to a Metal 4 queue. Splash then
falls back to the GPU. Use `OXIL_NO_METAL4=1 oxil-server --splash-m1`
with your usual model arguments to request Metal 3 for this process.
Prefix both ANE test commands below with `OXIL_NO_METAL4=1` as well.
The deployment target alone does not select the runtime queue.

On a cache miss the engine warms up and measures the GPU before serving, then
times two splits on 512 synthetic tokens with DFlash2 taps. A separate
validation pass per candidate checks all 52 layers. The slot is reset between
runs and on exit. Only a faster split that passes both error limits can win.
This optional prefill mode can change the next token and subsequent answers.
KL and greedy agreement are diagnostics, not acceptance thresholds for W8A8.
The default GPU path and the strict DFlash verification checks are unchanged.

### Numerical checks

For each layer, `G` is the full GPU FFN output, `P` the GPU-only leading
channels' down projection before the join, and `S` the joined result. All
three use the same normalized inputs. Validation passes `G` forward and
requires the final GPU logits to match the reference. Over all 512 × 6,656
elements in each layer, the worst errors must satisfy both limits:

- ANE contribution: `RMS(S - G) / RMS(G - P) <= 0.10`
- Whole FFN: `RMS(S - G) / RMS(G) <= 0.05`

Nonfinite values, zero denominators or incomplete coverage fail validation.
The reference replay and error reduction run only during calibration.
Ordinary hybrid prefill still checks for nonfinite outputs and ANE failures
before committing each layer. It replays the affected FFN on the GPU and
disables the split on failure. Earlier accepted layers remain in the cache.
The limits follow the [Splash ANE verification](https://github.com/timlikesai/splash-m1/blob/apple7-m1-1.5/runtime/ops/AneFfn.cpp#L705)
and [FFN tests](https://github.com/timlikesai/splash-m1/blob/apple7-m1-1.5/dev/tests/engine/ane_ffn_test.mm#L93).

### Startup profiles

The server stores both accepted and rejected calibrations in `splash-m1/`
under `--ssd-cache-dir` (default `~/.cache/oxil-hypic`). `--no-ssd-cache`
skips both reading and writing. Remove the corresponding `.plist` to
recalibrate. A cached zero skips all ANE setup. A positive hit still
loads the selected ANE programs. No prompts, token IDs or model data
are included in a profile.

The cache key includes the GPU, RAM, OS build, executable identity (including
the compiled-in kernels), KV mode, FFN quantization and file metadata for the
target and drafter configs and weight shards. It uses paths, device/inode,
sizes and nanosecond modification/change times to avoid hashing the entire
checkpoint at startup. A new build or a changed checkpoint invalidates the
key. Malformed profiles trigger calibration; incomplete runs are not saved.
Runtime failures retire the split and remove the saved choice. Three consecutive
512-row tap-capturing blocks starting before position 4096 that take over 115%
of the measured GPU time also retire it. The comparison excludes long-context
blocks because their attention costs are different.

The RMS profile format invalidates previous KL-only decisions. On M1 Max
SpeedD3, process start to healthy took 42.99 s on a miss and 6.37 s on a hit
with 6,144 channels. These are startup times for one pair of runs.

| M1 Max 64 GB, macOS 15.8.4, SpeedD3 Balanced | tok/s | worst ANE RMS | worst FFN RMS | KL | Greedy match |
|---|---:|---:|---:|---:|---|
| GPU | 113.80 | — | — | 0 | yes |
| ANE 4,096 of 19,968 | 125.08 | 3.13% | 1.28% | 0.005033 | yes |
| ANE 6,144 of 19,968 | 129.85 | 2.93% | 1.54% | 0.003071 | yes |

These are individual calibration timings. Both candidates passed the RMS
checks; performance depends on the device and load. The KL and greedy
columns compare the final position of that synthetic block only.
With the environment variables below, run `cargo test --release -p oxil-models
--lib glimmer_splash_profile_parity -- --ignored --nocapture` with the server
stopped. This SpeedD3 regression compares three sequential processes: default,
fresh calibration and cached selection. It checks that the fresh and cached
paths agree on FP32 logit digests, greedy IDs and KV positions for chunks of
128/512/1024/137 tokens. A GPU fallback must also match the default. A separate
diagnostic compares full logits at 32 teacher-forced positions after each
1,024-token Rust and documentation prefix against the GPU-only process.

On SpeedD3 with 6,144 channels, mean KL was 0.00886 for Rust and 0.00648
for documentation. Top-1 matched the GPU at 31/32 and 30/32 positions
respectively. Both server modes passed a separate five-request check for
binary search, JSON, weather and ticket tool calls, and streamed arithmetic.
This limited sample does not establish parity across complete sessions.

### Answer quality with active ANE (isolated test build)

An uninstalled local copy selected 4,096 or 6,144 channels for a controlled
comparison, without consulting a profile. Instrumentation confirmed at least
one hybrid block per request and no runtime fallback. The normal server still
enforces the calibration guard. All runs used SpeedD3 Balanced, Q4 DFlash2,
temperature zero, reasoning off, a fresh cache per process and the same prompts.
The evaluation counted task success, not identical wording.

| Task | GPU | 4,096 | 6,144 |
|---|---:|---:|---:|
| Python: first index with duplicates, merge overlapping intervals | 2/2 | 2/2 | 2/2 |
| JSON: deduplication and grouping names by team | 2/2 | 2/2 | 2/2 |
| Tool choice and exact arguments | 2/3 | 2/3 | 2/3 |
| Streaming arithmetic | 1/1 | 1/1 | 1/1 |
| Recall at 4,462 and 8,097 prompt tokens | 2/2 | 2/2 | 2/2 |

Each Python function passed 1,000 deterministic cases. The interval sort key
differed. All three returned JSON in ordinary text for the German ticket
request instead of a structured tool call. All three initially ran out of
tokens on the English ticket at 125; the table uses the 512-token tool retry.
Neither tool was executed.

Single-run TTFT in seconds (GPU / 4,096 / 6,144): 43.59 / 37.14 / 33.88 at
4,462 tokens (138 cached), 66.05 / 66.19 / 64.88 at 8,097 (none cached).
The second series reversed backend order. These ten greedy tasks do not
establish equivalent distributions, reliability on longer sessions, or a
stable speedup. They do not justify weakening the KL guard.

### Execution

Metal applies the same signed 32-wide Walsh–Hadamard rotation to each pair of
matrix operands and computes per-row symmetric INT8 scales. The ANE programs
take dynamic INT8 inputs, dequantize in MIL and return FP16 products. This
describes the interfaces; the compiler chooses the hardware instructions.
One matrix computes the offloaded gate and up rows together. Metal restores
their scales, applies the model's gated activation, rotates and requantizes
the intermediate rows. The second ANE matrix computes their partial down
projection. The GPU computes the complementary channels of all three
projections. Metal joins the partial outputs before residual normalization.
Two banks of weights and scales allow the next layer to be packed while the
ANE consumes the current one. Metal events order command buffers; the host
checks completion at cross-device boundaries. If evaluation fails or outputs
are nonfinite, the original inputs are still available for GPU replay of
that layer and the split is retired.

References: [QuaRot](https://arxiv.org/abs/2404.00456),
[HeteroLLM](https://arxiv.org/abs/2501.14794) and
[Splash M1](https://github.com/timlikesai/splash-m1/blob/apple7-m1-1.5/runtime/ops/AneFfn.cpp).

## Earlier FP16 up-projection experiment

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
