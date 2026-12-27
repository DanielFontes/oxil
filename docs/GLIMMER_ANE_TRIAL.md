# SpeedD3 GPU / Neural Engine prefill experiment

## Opt-in W8A8 FFN prefill

`oxil start --splash-m1`, `oxil restart --splash-m1`, `oxil serve --splash-m1`
and `oxil-server --splash-m1` request the same experimental mode. The switch
is process-local. Restart without it to skip all ANE setup. The default path
never loads AppleNeuralEngine.

The target is Apple7 Metal 3 or Metal 4 with Glimmer 30B, DFlash2, a 256 MiB scratch
arena and affine Q4/Q6/Q8 FFN weights in groups of 64. Only 512-row prefill
blocks qualify. The server uses private Apple APIs, which can change with
macOS. An incompatible model, layout, compiler or ANE evaluation leaves
the GPU responsible for the FFN. Check stderr for `Splash: selected ...`;
zero channels means GPU-only for the rest of the process.

On macOS 26 and later, an M1 can default to a Metal 4 queue. Both Metal 4
streams declare the shared IOSurfaces, intermediate buffers, validation
buffers and uniform rings as resident. The secondary stream waits on the
producer's shared event before computing the GPU prefix. CPU submission
to the ANE waits for the packed inputs, and the join waits for both devices.
The scheduling adapts the heterogeneous overlap principle in
[HeteGen](https://arxiv.org/abs/2403.01164) to GPU and ANE execution with
the existing Splash W8A8 partition. Use `OXIL_NO_METAL4=1 oxil restart --splash-m1`
to request the original Metal 3 experiment for one process.

`oxil status` and `oxil bench` read `/health.splash_m1` (`status`,
`ane_channels`, `hybrid_layers`). `active` means a split was selected.
The cumulative counter counts successful layer joins across all requests
since startup, excluding calibration. A short prompt can leave it at zero.
`fallback` means the GPU took over; inspect `oxil logs` for the reason.

With other model processes stopped, compare four sequential cold starts:

```sh
python3 scripts/compare_glimmer_splash.py "$GLIMMER_MODEL" "$GLIMMER_DRAFT"
```

Each run uses a temporary cache, the same prompt and greedy decoding.
The reported prompt rate uses time to first token, excluding startup.
Check the initial and final status and layer counts before attributing
a measurement to ANE execution. A single run does not establish a speedup.

On a cache miss the engine warms up and measures the GPU before serving, then
times two splits on 512 synthetic tokens with DFlash2 taps. A separate
validation pass per candidate checks all 52 layers. The slot is reset between
runs and on exit. Only a faster split that passes both error limits can win.
This optional prefill mode can change the next token and subsequent answers.
Metal 3 retains its original W8A8 policy with KL and greedy diagnostics.
Metal 4 additionally requires the same greedy token and absolute KL at
most `1e-6` on the calibration block's FP32 final logits. A faster split can
therefore be rejected. This check covers one position only.
GPU-only execution and DFlash verification follow upstream.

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

The cache key includes the Metal queue version, GPU, RAM, OS build, executable identity (including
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
