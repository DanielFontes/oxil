<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/oxil-banner-light.svg" />
    <img alt="OXIL — Low-level LLM engine pushing Apple Silicon to its limits." src="docs/assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>Zero cold starts. Infinite flow. Local on Mac.</strong><br />
  Built for heavy local coding sessions on Apple Silicon (M1 to M6). Frontier models, instant 500K resume, completely offline.<br />
  <em>Pure Rust + Direct Metal 4 · MLX, OXIL FITQ &amp; Zero-Copy GGUF v3.</em>
</p>

<div align="center">

English | [简体中文](docs/README.zh-CN.md) | [繁體中文](docs/README.zh-TW.md) | [日本語](docs/README.ja.md) | [한국어](docs/README.ko.md) | [Français](docs/README.fr.md) | [Deutsch](docs/README.de.md) | [Español](docs/README.es.md) | [Português](docs/README.pt-BR.md)

</div>

<p align="center">
  <a href="https://oxil.dev"><strong>oxil.dev</strong></a> ·
  <a href="https://oxil.dev/leaderboard">Live Mac Leaderboard</a> ·
  <a href="https://oxil.dev/compare">Compare</a> ·
  <a href="https://oxil.dev/compatibility">Mac Compatibility</a> ·
  <a href="https://oxil.dev/releases">Releases</a> ·
  <a href="https://huggingface.co/oxil-engine">Hugging Face</a>
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quality--verification">Verification</a> ·
  <a href="#latency--cold-resume">Latency</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#works-with-your-agents--desktop-apps">Agents &amp; Apps</a>
</p>

---

## Why OXIL

Running long-context coding agents (`OpenCode`, `Claude Code`) locally on a 64 GB MacBook hits three walls fast:

1. **Memory wall**: unquantized BF16 KV caches blow past 64 GB above `131K` tokens and trigger macOS VM compression (`0.065 tok/s`).
2. **TTFT wall**: editing a file in the middle of a `500K-1M` conversation, hitting `Esc`, switching between parallel agents, or restarting the server forces multi-minute recomputation.
3. **Generic dispatch overhead**: off-the-shelf operator graphs leave unified-memory bandwidth and Metal command-buffer headroom unused.

**OXIL** addresses all three natively on Apple Silicon: **`114-189 tok/s`** lossless Qwen4 coding & batched decode, **`Mistral 5 Nano 95B`** on **48 GB Macs (`34.94 GiB` FITQ, `0 MB` swap)**, a zero-`libmlx` **Universal Direct Metal 4 engine** (`Muse Glimmer 1.5`, `Qwen3-4B`), native **photo + video-with-audio (`Cohere ASR`)**, and **`~1M` (`986.4K`) live tokens inside `43.2 GB` of RAM** (`24.1 s` cold SSD resume) on a 2021 Apple M1 Max (64 GB).

> **Current scope (`v0.3.5` / `0.3.x` multi-format wave)**: OXIL runs **MLX safetensors**, **OXIL FITQ/LDLQ**, **FP8 E4M3 safetensors**, and **native zero-copy GGUF v3** on Direct Metal 4 so Apple Silicon users get maximum freedom across models and quantization labs (**Mistral**, **ISTA-DASLab**, **Unsloth**, and the open community) with **0% quality loss**.
> - **New in `v0.3.5` (`oxil notch`)**: Native macOS notch live telemetry HUD (`~330 KB` zero-dependency Swift binary, bundled via Homebrew, zero macOS permissions). Hover the MacBook notch (or simulated top notch on external monitors, Mac Studio, and Mac mini) for live decode `tok/s`, prefill progress, `HotLive` TTFT, `TQ4` KV cache, sparkline, RAM bar, and OXIL swap delta.
> - **Universal Dense GGUF + FP8 + Metal 4 NAX (`v0.3.4` - `v0.3.5`)**: Zero-copy GGUF v3 (`Q5_K` + all 13 GGML quants, embedded tokenizer, MLX `DFlash2` pairing) across **7 dense families** (`Muse Glimmer 1.5`, `Qwen3`, `Llama`, `Gemma3`, `Mistral`, etc.), FP8 E4M3 safetensors, `model.language_model.*` VL checkpoints (`#89`), **M5/M6+ Metal 4 NAX** affine QGEMM kernels (`direct-metal4-nax`), and **`HotSessionPool` + Decode-First** multi-agent batching.
> - **Mistral 5 Nano 95B Zero-Copy GGUF v3 & FITQ**: Direct `mmap` load (`~691 ms`, `72.3 MiB` owned RAM, zero conversion, `cos = 0.999976`, `32/32` bit-exact vs `llama.cpp`), **M5 NAX GGML MoE prefill**, lossless **adaptive MTP + SAM**, and full `TQ4` KV + `HYPIC` + NVMe SSD. Flagship pick: [`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) **`IQ3_S`** (`3.25 bpw`, `38.34 GB` GPU, **`99.9%` recovery** vs `56.46 GB` base across AIME25 `92.71`, GPQA-D `89.39`, LiveCodeBench v6 `89.14`, Terminal-Bench 2.1 `87.64`, DeepSWE 1.1 `69.91` for 48-64 GB Macs; `IQ2_S` `32.4 GB` & `IQ2_XXS` `26.5 GB` for 36 GB Macs).
> - **Stabilized MLX + FITQ + Universal Metal 4**: **`Mistral 5 Nano 95B`** (`26.0 GiB` `OXIL Lite`, `34.94 GiB` `Q2.5-FITQ`, `44.2 GiB` `Q3`, `59.0 GiB` Native MXFP4+FP8+ViT), **`Qwen4-35B-A3B`** (`1M` `TQ4` KV, `PLE mmap`, Vision, `MTP`, `DFlash2`, `B=1..32`), **Universal Direct Metal 4** (**`Meta Muse Glimmer 1.5 30B`**, **`Qwen3-4B`**), native **`Cohere Transcribe 2.0 Nano` ASR**, OpenAI **`/v1/responses`** + `/v1/chat/completions` + Anthropic **`/v1/messages`** (`Claude Code`, `Codex`, `Mistral Vibe`, `Pi`, `OpenCode`), and the multi-format **`oxil bench --eval --share`** leaderboard ([`oxil.dev/leaderboard`](https://oxil.dev/leaderboard)).

---

## Benchmarks

All numbers below were measured sequentially on the same **2021 Apple M1 Max (64 GB unified memory, 400 GB/s bandwidth, macOS, Direct Metal 4 / `libmlx 0.32.5–0.33.0`)**. Community benchmark reports on M1 / M2 / M3 / M4 / M5 / M6 Macs can be submitted directly via `oxil bench --eval --share` ([`oxil.dev/leaderboard`](https://oxil.dev/leaderboard)) or [`scripts/bench_mac.py`](scripts/bench_mac.py).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/oxil-bench-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/oxil-bench-light.svg" />
    <img alt="OXIL vs oMLX 0.8.5 Benchmarks and 64 GB Memory Gauge" src="docs/assets/oxil-bench-dark.svg" width="100%" />
  </picture>
</p>

### 1. Throughput & Long Context vs `oMLX 0.8.5` (`Qwen4-35B-A3B-Uncensored-oQ4e-mtp`)

| Workload | `oMLX 0.8.5` | `OXIL` | Gain / Advantage | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Cold prefill (`16K` tokens) | `376 tok/s` | **`717 tok/s`** | **`1.91x`** | Exact parity |
| Cold prefill (`131K` tokens) | `384 tok/s` | **`695 tok/s`** | **`1.81x`** | `18/18` bit-exact tokens |
| Decode (Coding, greedy live HTTP) | `45.3 tok/s` | **`102.0 - 132.4 tok/s`** | **`2.25 - 2.92x`** | Lossless `DFlash2` (`HC L=8` + `concat_many`) |
| Decode (Coding, `temp = 0.6`) | `67.0 tok/s` | **`121.8 tok/s`** | **`+82%`** | Exact Leviathan rejection sampling |
| Decode (`131K` cliff) | `0.065 tok/s` (VM swap) | **`55.2 tok/s`** (`35.6 GB` RAM) | **`7.5x` smaller KV** | `21/21` bit-exact through EOS |
| `~1M` (`986.4K`) context + live decode | OOM (`> 64 GB`) | **`43.2 GB` RAM · `98.8 tok/s`** | **`498 tok/s` prefill** | `5/5` needles verbatim · `270 ms` `hot_live` |
| `~1M` (`986.4K`) cold server-restart SSD | OOM (`> 64 GB`) | **`24.08 s`** (`12.04 GB` SSD) | **`83.6x`** vs cold | `986,391` tokens hydrated (`62` chunks, `43.3 GB`) |
| `500K` cold server-restart SSD resume | `~17 min` (OOM on 64 GB) | **`3.29 - 3.32 s`** (`5.9 GB` SSD) | **`~307 - 350x`** | `KL = 0.00473`, `3/3` needles |

#### Feature-Parity Long-Context Duel vs `oMLX 0.8.5` (`PLE` Offload + `MTP` + `TQ4` Active on Both)

Measured on the same 4-bit checkpoint as Section 1 (`dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp`) with `oMLX 0.8.5` running in an isolated `--base-path` with its own `qwen4_ple_ssd_offload`, `mtp_enabled`, and `turboquant_kv_enabled` (`4-bit`) all turned on:

| Agent Workload (`2K -> 128K`) | `oMLX 0.8.5` (`MTP` + `TQ4`) | `OXIL v0.1.3` (`MTP` only) | `OXIL v0.1.3` (`Dual-Drafter`) | Gain (`OXIL` vs `oMLX`) |
| :--- | :---: | :---: | :---: | :---: |
| Warm Turn-2 TTFT (`2K` / `8K`) | `469 ms` / `507 ms` | **`115 ms`** / **`115 ms`** | `121 ms` / `118 ms` | **`4.1 - 4.4x` faster** (`HotSession`) |
| Warm Turn-2 TTFT (`32K` / `64K`) | `1,051 ms` / `1,583 ms` | **`129 ms`** / **`137 ms`** | `129 ms` / `143 ms` | **`8.1 - 11.6x` faster** (flat `O(1)`) |
| Warm Turn-2 TTFT (`128K`) | `2,665 ms` | **`127 ms`** | `129 ms` | **`20.9x` faster** |
| Long-context decode (`32K` / `64K`) | `57.2` / `50.3 tok/s` | `72.8` / `69.1 tok/s` | **`88.3` / `84.8 tok/s`** | **`+54% / +69%`** (`+27% / +37%` MTP parity) |
| Long-context decode (`128K`) | `43.2 tok/s` | `67.5 tok/s` | **`95.2 tok/s`** | **`2.20x`** (`+56%` MTP parity, both `Heavy` therm) |
| Mid-context edit (`8K`, identical prompt) | `12.92 s` (`13.04 s` BF16) | `4.08 s` | **`3.91 s`** (`HYPIC`) | **`3.3x` faster** |
| Cold prefill (`64K` / `128K`) | `564` / `545 tok/s` | `618` / `597 tok/s` | **`673` / `664 tok/s`** | **`+19% / +22%`** (`+9.5%` MTP parity) |

*(Methodology disclosures: (1) `oMLX 0.8.5` and `OXIL MTP-only` both ran under Darwin `Heavy (2)` thermal load across all points, whereas `OXIL Dual-Drafter` ran cooler (`Nominal` through `64K`, `Moderate` at `128K`); (2) because the harness embedded the run label in generated Rust comments, `oMLX` received `+10–12%` longer sweep prompts (`175.4K` tok vs `159.2K` for `OXIL MTP` and `156.9K` for `OXIL Dual` at `128K`), whereas the `8K` mid-edit (`7,997` tok) used identical prompts. Native Rust advantage: `oxil-server` is a compact standalone binary (`7.8 MiB` unpacked / `3.6 MiB` release tarball) with zero Python/`transformers`/`xgrammar` dependencies and never executes `trust_remote_code`. In the same test run, `oMLX 0.8.5` returned HTTP `409` on `ukisai/Swift-Qwen4-35B-A3B-MLX-4bit` due to `language_model.model.mtp.*` keys and on `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` due to missing `xgrammar`.)*

### 2. Universal Checkpoints + Multimodal Vision & Video (`DFlash2` + `MTP` Enabled)

| Workload | `oQ4e-mtp` (`35.7 GB` RAM) | `lmstudio-community MLX-4bit` (`32.7 GB` RAM) | `ukisai/Swift-Qwen4 MLX-4bit` (`34.4 GB` RAM) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Cold boot + Metal warmup | **`9.49 s`** (`764 ms`) | **`6.02 - 6.53 s`** (`110-248 ms`) | **`7.12 s`** (`497 ms`) | Auto-normalizes `F16` scales, PyTorch `conv1d`/`patch_embed`, & BF16 `MTP` |
| Coding decode (greedy LRU, 450 tok) | **`102.0 - 132.4 tok/s`** | **`103.9 tok/s`** | **`89.9 tok/s`** (`97.8` @ `temp=0.6`) | Lossless `DFlash2` `L = 8` (`al = 4.78-4.90`) |
| Bundled `MTP` standalone (`--no-dflash`) | `~78 tok/s` (quantized) | *(no bundled `MTP`)* | **`75.7 - 77.0 tok/s`** (**`89.8-91.7%`** acc) | Native BF16 `gather_mm` MTP head (`25 ms/step`) |
| `<think>` prose + math (`temp = 1.0`, `high`) | **`77.6 - 78.1 tok/s`** (`MTP`) | **`65.4 - 81.7 tok/s`** (`DFlash2 <-> L=1`) | **`93.9 tok/s`** (`al = 4.18`, `DFlash2 <-> MTP`) | `-54%` median `<think>` tokens on agentic tasks + adaptive dual-drafter |
| OpenAI PNG photo (cold ViT) | `1,058 ms` TTFT · `71.3 tok/s` | **`363 ms`** TTFT · `96.6 tok/s` | **`989 ms`** TTFT · `58.3 tok/s` | Off-worker async CPU decode + exact ViT OCR |
| Turn 2/3 follow-up (`hot_live`) | **`107.5 ms`** (`hot=True`) | **`87.3 - 95.0 ms`** (`hot=True`) | **`128.6 ms`** (`18.7K` ctx, `hot=True`) | `0 ms` CPU decode & `0 ms` ViT (`MediaCache`) |
| 3-second MP4 video (`video_url`) | `1,061 ms` TTFT · `79.1 tok/s` | **`770 ms`** TTFT · **`75.2 tok/s`** | *(same `vision_tower` pipeline)* | Off-worker `ffmpeg` + batched `EvalBatch` frames |

### 3. Mistral 5 Nano `95B-A7B` (Pure Direct Metal 4, `48 GB` FITQ & `64 GB` Q3) & Batching (`v0.2.0`)

Measured live on the same **2021 Apple M1 Max (64 GB, `kv=tq4`, zero `libmlx`, built-in `MTP depth=3`)** running [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP) (`34.94 GiB`, 48 GB+ Macs) and [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP) (`44.17 GiB`, 64 GB+ Macs):

| Mistral 5 Nano `95B-A7B` Gate (M1 Max 64 GB, Pure Direct Metal 4) | `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 GB+) | `OXIL-Q3-MTP` (`44.17 GiB`, 64 GB+) | Notes |
| :--- | :---: | :---: | :--- |
| Deterministic `--eval` Quality Suite (`code`, `math`, `tool`, `NIAH`) | **`4/4 QUALITY VERIFIED`** | **`4/4 QUALITY VERIFIED`** | `0.0 MB` swap · SHA-256 verified |
| Held-Out 4K-Token PPL & FP32 KL vs Native `MXFP4` (`63.33 GiB`) | **`5.165` PPL · `0.0704` KL** (`90.0%` Top-1) | `5.247` PPL · `0.0844` KL (`88.6%` Top-1) | FITQ+LDLQ beats 3-bit affine at **`-9.23 GiB`** RAM |
| Official `effort=max` Reasoning Parity (`MMLU-Pro` / `AIME25` / `GPQA-D`) | **`85.0%` / `83.3%` / `72.0%`** | — | Completed: `88.5%` / `100%` / `92.3%` (ref: `83%`/`88%`/`81%`) |
| Coding Decode (`oxil bench`, greedy / `temp=0.6`) | **`54.0` / `57.2 tok/s`** (`+26.5%`) | **`50.4` / `50.4 tok/s`** (`61.1` peak off) | `Q2.5-FITQ` runs `+13.5%` faster sampled than Q3 |
| Continuous Batching (`B=4` / `B=8` aggregate) | **`81.3` / `83.9 tok/s`** (pure dec) | **`78.8` / `83.7 tok/s`** | `0.0 MB` swap · `SWARM B=3` `69.8–70.3 tok/s` |
| Cold Prefill (`16K` / `128K`, `T=512` grouped MMA) | **`205–222.8`** / **`184.0–186.7 tok/s`** | **`209–223.3`** / **`186.0 tok/s`** (`+8.8%`) | `1.24 s` cold load (`14x` vs Python MLX) |
| **NIAH `128K`** (`~131K` tok, `oxil bench --long --context 128k`) | **`2/2` · `45.4–53.3 tok/s`** · **`349 ms`** T2 | **`2/2` · `53.2 tok/s`** (`+24%`) · **`348 ms`** T2 | Turn-2 latency cut **`-41.6%`** vs `v0.1.9`, `0.0 MB` swap |
| **NIAH `268K` SSD (`M5S1`) & Mid-Edit (`HYPIC-M5`)** | `34.9 ms` `M5S1` · `1.83x` `HYPIC` | **`21.5 s` SSD (`83x`)** · **`73.6 s` HYPIC (`24.4x`)** | `2/2` needles · `32.8–35.0 tok/s` decode |
| **NIAH `524K`** (`524,194` tok, `kv=tq4`) | **`2/2` · `23.1 tok/s`** (`130.7` prefill) | **`2/2` · `20.6 tok/s`** (`103.1` prefill) | **`1.85 GiB`** `TQ4` KV, **`0.0 MB` swap** |

### 4. Universal Direct Metal 4 Engine (`Muse Glimmer 1.5 30B`, `Qwen3-4B`) & Native Audio/Video (`v0.2.0`)

**Fork defaults:** [Glimmer DFlash2 and Q4/Q6/Q8 Metal optimizations](docs/GLIMMER_OPTIMIZATIONS.md)
are enabled on compatible shapes. Set `OXIL_UNIV_GLIMMER_OPTS=0` before
starting the server to disable them. The benchmark results below predate these changes.

**Optional M1 prefill:** `oxil restart --splash-m1` enables [experimental
GPU + Neural Engine calibration](docs/GLIMMER_ANE_TRIAL.md) for Glimmer 30B
with DFlash2. The first run tests speed and numerical error, then caches
the decision. W8A8 prefill can change answers. Use `oxil restart` without
the flag to return to GPU-only execution.

OXIL `v0.2.0` adds a **Pure Direct Metal 4 universal runtime** (zero `libmlx`, fused `BQ=64` prefill attention, `TG=128` QMV + SwiGLU fusion, `TQ4` KV cache, `DFlash2` auto-discovery, and full **`B=1..32` continuous batching + 4-slot `HotSessionPool` / `<1 ms` cross-slot `HotFork` / `ParkedSide`** across OpenAI & Anthropic SSE) plus a **native Rust + Direct Metal 4 `Cohere Transcribe 2.0 Nano` ASR engine (`912 MB`, `0 MiB` idle RAM)** for end-to-end **video-with-audio & audio** analysis:

| Universal Engine / Media Gate (M1 Max 64 GB, Pure Direct Metal 4) | Measured Result | Memory / KV | Quality Verification |
| :--- | :---: | :---: | :--- |
| **`Meta Muse Glimmer 1.5 30B`** + `DFlash2` (`oxil models pull glimmer-1.5`) | **`31.6–35.6 tok/s`** (`42.1` tools, `40.2` @ 15K) | `13.6 GiB` RAM · `102 MiB` KV | **`4/4 QUALITY VERIFIED`** · `1,857 ms` cold TTFT (`4.3x` vs pre-warmup) |
| **`Muse Glimmer 1.5`** Long Context (`26K` / `110K` live `TQ4` NIAH) | **`2/2 PASS`** (`118` @ 15K / `100` @ 26K prefill) | `160.9` / `492.7 MiB` KV | **`0.0 MB` swap** · `836 ms` Turn-2 @ 15K |
| **`Qwen3-4B-4bit`** (`< 24 GB` / edge Macs, `2.07 s` load) | **`71.0–73.4 tok/s`** · **`313 tok/s`** 17K prefill | `2.78 GiB` RAM · `106 ms` TTFT | **`4/4 QUALITY VERIFIED`** · `462 ms` Turn-2 · `0.0 MB` swap |
| **`Cohere Transcribe 2.0 Nano`** (`oxil models pull transcribe-nano`) | **`0.00% WER`** (FLEURS `en_us` & `fr_fr`) | **`0 MiB` idle** (`912 MB` lazy) | `0.48–1.42 s` ASR · E2E `video_url` + `input_audio` on Qwen4, Mistral 5 & Glimmer |

#### Continuous Batching (`B=1..8`, Direct Metal 4, M1 Max 64 GB, `0.0 MB` swap)

| Model (Direct Metal 4) | `B=1` Decode | `B=4` Aggregate | `B=8` Aggregate | Peak Footprint / Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Swift-Qwen4-35B-A3B` (`4-bit` + `DFlash2`) | **`114.6 / 116.9 tok/s`** (`154.9` code eval) | **`116.9 tok/s`** | **`189.6 tok/s`** | `33.3 GiB` RAM at `B=8` (`+0.0 MB` swap) · **`4/4 QUALITY VERIFIED`** |
| `Mistral 5 Nano 95B-A7B` (`OXIL-Q2.5-FITQ-MTP`) | **`54.0 / 57.2 tok/s`** (`MTP-d3`) | **`81.3 tok/s`** | **`83.9 tok/s`** | `34.94 GiB` 48 GB+ pack · **`4/4 QUALITY VERIFIED`** |
| `Mistral 5 Nano 95B-A7B` (`OXIL-Q3-MTP`) | **`61.1 tok/s`** (`off`) / `50.4` (`bench`) | **`78.8 tok/s`** | **`83.7 tok/s`** | `69.8 tok/s` `SWARM B=3` · **`4/4 QUALITY VERIFIED`** |
| `Meta Muse Glimmer 1.5 30B` (`4-bit` + `DFlash2`) | **`31.6–36.7 tok/s`** (`DFlash2` solo) | **`25.8 tok/s`** | **`49.3 tok/s`** | `99.7%` `HotFork` · `695 ms` Turn-2 `HotLive` · OpenAI + Anthropic SSE |
| `Qwen3-4B` (`4-bit` Universal Metal 4) | **`70.6–73.4 tok/s`** | **`131.7 tok/s`** | **`235.6 tok/s`** | `99.7%` `HotFork` · `211 ms` Turn-2 `HotLive` · `79 ms` `ParkedSide` |

---

## Quality & Verification

<p align="center">
  <img alt="OXIL HumanEval 164/164 Pass@1 and Throughput on M1 Max 64 GB" src="docs/assets/oxil-humaneval.png" width="100%" />
</p>

Every optimization is gated against unquantized BF16 reference logits and official coding evaluations:

| Verification Gate | Measured Result | Speed / Memory | Repro Command |
| :--- | :--- | :--- | :--- |
| Official OpenAI `HumanEval` (`164/164`, Qwen4 `xhigh` thinking, `temp=1.0`, `top_p=0.95`, `top_k=20`) | **`95.73%` (`157/164` `pass@1`)** · `0` syntax errors | **`105.0 tok/s`** mean (`103.9` median, `106,014` tok) | `scripts/verify_quality.py --humaneval --reasoning-effort xhigh` |
| Official OpenAI `HumanEval` (`164/164`, direct greedy, `max_tokens=512`) | **`91.46%` (`150/164` `pass@1`)** | **`131.5 tok/s`** mean (`135.5` median, `33,124` tok) | `scripts/verify_quality.py --humaneval` |
| Speculative decode parity (`DFlash2` & `MTP`) | **`129/129` bit-exact** (greedy, `bf16` KV) · Leviathan exact (`TVD < 0.005`) | `109.2 - 132.4 tok/s` (`1.88 - 2.18x`) | `scripts/verify_quality.py --kld` |
| Long-context KV & cache KLD vs BF16 | `0.000` (short) · `0.053` (`16K` `TQ4`) · `0.070` (`Quest >131K`) · `0.005` (`500K` SSD) | `21/21` exact through EOS at `131K` · `5/5` needles at `986.6K` | `oxil-bench qwen4 --compare-bf16` |
| Long-context `NIAH` (`16K -> 478.5K`, `TQ4`) + `HYPIC 32K` | **`13/13` (`100%`) exact needles** + `HYPIC 32K` **`2/2` needles** (`19,688` tok stitched from NVMe) | **`38.98 GiB`** at `478.5K` (`+6.92 GiB` over `32.06 GiB` boot; `39.18 GiB` at `606.7K` in sweep, `+9.41 MiB/1K` steady-state) | `oxil-bench` + `NIAH` suite |
| 30-Min Continuous Thermal Soak (`PLE mmap` + `DFlash2`, 275×450 tok + 25×8K prefill) | **`123,750` tok**, `0` errors · **`-2.12%` thermal drift** (`89.44 -> 87.54 tok/s`, Darwin `Heavy (2)`) | Min 1 `85.7` -> Min 30 `88.0 tok/s` · **flat RAM `21.31 -> 22.55 GiB`** (`pressure=ok`) | `scripts/bench_thermal_soak.py --duration-mins 30` |

> **Note on `tq4` vs `bf16` greedy parity:** `DFlash2` and `MTP` use exact lossless rejection sampling (`KL = 0` against the target forward pass). Under `--kv-quant tq4` (default, 3.8x smaller KV for 128K–1M contexts), normal 1-ULP GPU floating-point non-associativity between `M=1` GEMV and `M=2..8` GEMM can cross a 4-bit Lloyd-Max bin boundary and flip exact `0.0`-margin greedy ties on long runs. For strict **byte-identical greedy spec-vs-AR parity** (`12/12`), use `--kv-quant bf16` (`oxil config set kv_quant bf16`).

#### Quantization & `PLE mmap` Showdown (`OpenAI HumanEval 164/164`, `temp = 0.0`, M1 Max 64 GB)

| Checkpoint & `PLE` Mode (`oxil v0.1.3`) | Boot Time | Boot RAM | RAM @ `128K` (~161K tok) | `HumanEval 164/164` | Mean Decode | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `ukisai/Swift-Qwen4 4-bit` (`PLE ram` + `DFlash2`) | `6.05 s` | `32.07 GiB` | `35.49 GiB` | **`147/164` (`89.63%`)** | **`140.8 tok/s`** | `606.7K` tok in `39.18 GiB` |
| `ukisai/Swift-Qwen4 4-bit` (`PLE mmap` + `DFlash2`) | **`4.06 s`** | **`21.31 GiB`** | **`24.82 GiB`** | **`147/164` (`89.63%`)** | **`139.4 tok/s`** | **`-10.76 GiB` RAM, same `147/164` (`163/164` identical, `PLE KL=0`), `-1.0%` speed** |
| `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (`PLE mmap` + `DFlash2`) | `4.56 s` | **`17.30 GiB`** | **`20.82 GiB`** | **`149/164` (`90.85%`)** | `131.2 tok/s` | Low general Aya KL (`0.182` per HF card), best `32-36 GB` long-ctx |
| **`mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp`** (`PLE mmap` + `DFlash2`) | `4.06 s` | **`14.47 GiB`** | **`18.09 GiB`** | **`149/164` (`90.85%`)** | **`136.0 tok/s`** | **Best `24 GB` default (`+24.4 pp` HumanEval vs `3bit-text` at same RAM)** |
| `mlx-community/Qwen4-35B-A3B-3bit-text` (`PLE mmap`, no spec) | `2.55 s` | `14.37 GiB` | `16.30 GiB` (`64K`) | `109/164` (`66.46%`) | `58.6 tok/s` | Uniform 3-bit (no imatrix, no MTP/DFlash); `oQ2.5e` strongly preferred |

*(Speculative ablation on `Swift-Qwen4 4-bit`: `L=1` `60.9` -> `MTP only` `79.9` -> `Dual-Drafter` `99.8` -> **`DFlash2 only` `102.2 tok/s` (`+68%` vs `L=1`)** on coding greedy, and `60.5` -> `88.6 tok/s` (`+46%` vs `L=1`) at official Qwen4 `temp=1.0`. Setting `oxil config set no_mtp true` saves **`1.58 GiB`** on BF16-MTP checkpoints like `Swift-Qwen4` (`~0.5 GiB` on quantized `oQ*e-mtp`) while keeping peak coding/math speed; server-side `MTP` telemetry wins on technical prose (`+11.9%` vs `L=1`, `+6.6%` vs `DFlash2-only`) and tool calls (`+28.5%` vs `L=1`, `+15.5%` vs `DFlash2-only`).)*

---

## Latency & Cold Resume

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/oxil-latency-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/oxil-latency-light.svg" />
    <img alt="OXIL Latency Before vs After" src="docs/assets/oxil-latency-dark.svg" width="100%" />
  </picture>
</p>

| Scenario | Before | After (`OXIL`) | Speedup | Verification |
| :--- | :---: | :---: | :---: | :--- |
| Multi-session turn (`18K-60K`, `OpenCode`) | `65-79 s` (miss) | **`102-199 ms`** (4-slot pool) | **`~350x`** | Exact |
| Mid-context edit (`8K`, vs `oMLX`) | `25.4 s` | **`2.6 s`** (`HYPIC-Qwen4`) | **`9.8x`** | `16/16` exact |
| `Esc` cancel + rewind (`72K` / `987K`) | `70.9 s` | **`0.17 s`** / **`0.19 s`** (`4-CP rewind`) | **`427x`** | Exact (`2/2` needles at `987K`) |
| Mid-context edit (`500K`, edit @ `250K`) | `~17 min` | **`35 s`** (`HYPIC` + `DriftGuard`) | **`29x`** | `3/3` edited needles |
| Cold NVMe SSD resume (`500K` / `~1M`) | `~17 min` / `~34 min` | **`3.3 s`** / **`24.1 s`** (`0 GB` RAM) | **`307x`** / **`84x`** | `KL 0.005` / `986,391` tok |

---

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/oxil-arch-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/oxil-arch-light.svg" />
    <img alt="OXIL 3-Tier Cache and Custom Metal Core Architecture" src="docs/assets/oxil-arch-dark.svg" width="100%" />
  </picture>
</p>

- **Tier 1 (`HotSessionPool` RAM)**: Retains concurrent `OpenCode` sessions/sub-agents hot in RAM scaled by unified RAM tier (`1` slot / `1.5 GiB` on 24 GB, `2` slots / `2–3 GiB` on 32–36 GB, `3–4` slots / `4–32 GiB` on 48–512 GB), parks sessions during title side-calls, keeps a `3–4`-checkpoint rewind ring (`0` KV copy) for `< 1 ms` `Esc` recovery, and caches per-turn tokens (`10x` faster tokenization).
- **Tier 2 (`HYPIC-Qwen4` & `HYPIC-M5`)**: Composes recurrent linear-attention states (`Gated DeltaNet` / `Gated DeltaProduct`) algebraically (`M_full = M_seam @ M_body`) on long half-life heads, shifts Pre-RoPE QSA/DSA keys (`EPIC` `LegoLink` `w = 64` seam), and enforces fail-closed `DriftGuard` (`2.6 s` @ `8K` Qwen4, `73.6 s` `24.4x` @ `268K` Mistral 5).
- **Tier 3 (`NVMe SSD Store` & `M5S1`)**: Streams `.safetensors` chunks asynchronously with zero-copy `mmap`, parallel `Blake3` checks, adaptive chunking, and strict `--ssd-max-gb` LRU eviction (`3.3 s` @ `500K` / `24.1 s` @ `~1M` Qwen4; `21.5 s` `83x` @ `268K` Mistral 5).
- **Direct Metal 4 Core**: `TurboQuant TQ4` (`Block-H64` Walsh-Hadamard + Lloyd-Max 4-bit, `6.20 MB / 1K` Qwen4 · `1.85 GiB` @ `524K` Mistral 5), **FITQ Trellis + QTIP Block-16 LDLQ** GPU quantizer & decoder (`34.94 GiB` Mistral 5 95B on 48 GB Macs), 2-stage `DSA` / `Quest-RoPE` sparse attention, adaptive lossless `DFlash2` (`L = 1..16`) <-> `MTP` switching, continuous batching (`B = 1..32`), zero-`libmlx` **Universal Direct Metal 4** (`Muse Glimmer 1.5`, `Qwen3-4B`), and native Metal 4 **`Cohere Transcribe 2.0 Nano` ASR**.

---

## Quickstart

### Hardware Requirements & Recommended Models

- **OS & Silicon**: **macOS 14+ on Apple Silicon** (M1 / M2 / M3 / M4 / M5 / M6+)
- **Runtime**: **`libmlx`** (`brew install mlx`, installed automatically by Homebrew or `install.sh`), optional **`ffmpeg`** (`brew install ffmpeg`, for `video_url` inputs); Rust `1.88+` is only needed when building from source
- **Full Fused Metal Acceleration**: OXIL's custom Metal `MoE` and `Hyper-Connection` decode kernels accelerate **all MLX affine bit-widths (`2`, `3`, `4`, `5`, `6`, `8`-bit)** including mixed `gate_up`/`down` checkpoints (`oQ2.5e`, `oQ3e`, `oQ6e`, `Swift 6-bit`, or any HF `org/repo` such as `unsloth 4b/5b`), paired with automatic NVMe PLE offload (`-8.3` to `-21.5 GiB` RAM depending on bit-width, **`-10.7 GiB` on 4-bit**, **`KL = 0.000` bit-exact**) on `<= 40 GB` Macs.

#### Recommended Models by Mac RAM *(all verified, ungated, non-uncensored checkpoints)*

| Mac RAM | Profile (`oxil setup`) | Primary Recommended Model | Est. Boot RAM | PLE Mode | Pull Preset & Alternatives |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`96–128 GB+`**<br>*(Mac Studio / Ultra / M2–M5 Max MBP)* | `studio` | [`mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp`](https://huggingface.co/mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp)<br>*Near-lossless 8-bit + Vision + MTP, 500K–1M exact `TQ4`* | `~59 GiB` | `ram` | `oxil models pull swift-qwen4-8bit`<br>Qwen4 alt: `swift-qwen4-6bit` (`~45 GiB`) or `swift-qwen4` (`32.1 GiB`)<br>**Mistral 5 95B**: `oxil models pull mistral5-native` (`59 GiB`, `MXFP4+FP8+ViT`, `KL=0`) |
| **`64 GB`**<br>*(M1–M5 Max)* | `full` | [`ukisai/Swift-Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit)<br>*Peak speed (`140.8 tok/s` HE, `89.6%`), `606K+` exact in `39.2 GiB`* | `32.1 GiB`<br>*(measured)* | `ram` | `oxil models pull swift-qwen4` *(auto-bundles `dflash2`)*<br>Qwen4 alt: `swift-qwen4-6bit` (`~30 GiB`) or `swift-qwen4-8bit` (`~37 GiB`) via `ple_offload mmap`<br>**Mistral 5 95B**: `oxil models pull mistral5-q3` (`44.2 GiB`, `97.56%` HE, `0 MB` swap) |
| **`48 GB`**<br>*(M3/M4/M5 Pro/Max)* | `high` | [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP) or [`Swift-Qwen4 4-bit`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit)<br>*`34.94 GiB` Mistral 5 FITQ (`54–57 tok/s`, `128K–524K`, `0 swap`) or Qwen4 (`139 tok/s`, `1M`)* | `34.9 GiB` / `21.3 GiB` | `mmap` | **Mistral 5 95B**: `oxil models pull mistral5-q2.5` (`34.94 GiB`, `0 MB` swap)<br>**Qwen4 35B**: `oxil models pull swift-qwen4` (or `swift-qwen4-6bit` w/ `mmap`) |
| **`32–36 GB`**<br>*(M1–M5 Pro/Max)* | `balanced` | [`ukisai/Swift-Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit) or **`Muse Glimmer 1.5 30B`**<br>*Lowest KL Qwen4 (`21.3 GiB`) or Pure Metal 4 `glimmer-1.5` (`13.6 GiB` + `DFlash2`)* | `21.3 GiB` / `13.6 GiB` | `auto`<br>(`mmap`) | `#1`: `swift-qwen4` (`21.3 GiB`) · `#2`: `glimmer-1.5` (`13.6 GiB`, `110K+` `TQ4`)<br>`#3`: `qwen4-oq3e` (`17.3 GiB`, `256K–1M`) · `#4`: `qwen4-oq2.5e` (`14.5 GiB`) |
| **`24 GB`**<br>*(Air / mini / M4 Pro)* | `compact` | [`mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp) or **`Muse Glimmer 1.5 30B`**<br>*2.5-bit Qwen4 (`14.5 GiB`) or `glimmer-1.5` (`13.6 GiB`, `0` swap)* | `14.5 GiB` / `13.6 GiB` | `auto`<br>(`mmap`) | `oxil models pull qwen4-oq2.5e && oxil models pull dflash2`<br>Or Pure Metal 4: `oxil models pull glimmer-1.5` |
| **`8–18 GB`**<br>*(MacBook Air / Base)* | `edge` | **`Qwen3-4B-4bit`** *(Universal Direct Metal 4 — shipped in `v0.2.0`!)*<br>*`71–73 tok/s`, `313 tok/s` prefill, `4/4` eval verified, `0` swap* | `2.8 GiB`<br>*(measured)* | `n/a` | `oxil models pull qwen3-4b` (plus `oxil models pull transcribe-nano` `912 MB` ASR) |

*(Measured Boot RAM includes `oxil-server` runtime + `DFlash2` + `MTP` overhead via Darwin `phys_footprint`. On tight-memory Macs, `oxil config set no_mtp true` runs `DFlash2`-only mode and saves up to `1.58 GiB` RAM on BF16-MTP checkpoints like `Swift-Qwen4` (`~0.5 GiB` on quantized `oQ*e-mtp`) while keeping peak coding speed.)*

### 1. Install `oxil` & pull a model (`GGUF v3`, `FITQ`, or `MLX`)

**Prebuilt macOS arm64 binary (fastest, no Rust/Xcode required):**

```bash
# Option A: Homebrew (installs libmlx + oxil + oxil-server automatically)
brew install zach0028/oxil/oxil

# Option B: One-line installer (downloads SHA-256 verified release tarball to ~/.local/bin)
curl -fsSL https://raw.githubusercontent.com/zach0028/oxil/main/scripts/install.sh | sh
```

> **Note (`libmlx >= 0.33.0`)**: Prebuilt macOS binaries require Homebrew `mlx >= 0.33.0`. If you have an older `mlx` installed (e.g. `0.32.5`), run `brew upgrade mlx` (`oxil doctor` verifies the exact ABI match).

**Or build from source:**

```bash
brew install mlx
git clone https://github.com/zach0028/oxil.git && cd oxil
make install          # builds & installs `oxil` + `oxil-server` to ~/.local/bin
```

**Then inspect your Mac's memory profile and pull a matched checkpoint (`oxil models pull` activates it automatically):**

```bash
oxil doctor                     # chip, unified RAM, libmlx, checkpoints, and Memory Advisor
oxil setup                      # interactive profile picker (Mistral 5, Qwen4, Glimmer 1.5, Qwen3)

# NEW in v0.3.0 — Zero-copy GGUF v3 (ISTA-DASLab GSQ-RCO IQ3_S: 38.3 GB GPU, 99.9% recovery, 48-64 GB Macs)
oxil models pull nemochonk-iq3_s          # or: ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_S
# Also: nemochonk-iq3_xxs (35.4 GB) | nemochonk-iq2_s (32.4 GB) | nemochonk-iq2_xxs (26.5 GB, 36 GB Macs)

# Or OXIL FITQ / MLX presets:
oxil models pull mistral5-lite  # Mistral 5 Nano 95B for 32-36 GB Macs (26.0 GiB FITQ + lazy Vision/Audio)
oxil models pull mistral5-q2.5  # Mistral 5 Nano 95B for 48 GB+ Macs (34.94 GiB FITQ+LDLQ, 0 swap)
oxil models pull mistral5-q3    # Mistral 5 Nano 95B for 64 GB+ Macs (or `mistral5-native` on 96+ GB)
oxil models pull swift-qwen4    # Qwen4 35B default (~2x speed w/ auto-bundled DFlash2)
oxil models pull glimmer-1.5    # Meta Muse Glimmer 1.5 30B + DFlash2 (Universal Direct Metal 4)
oxil models pull transcribe-nano # Optional: Cohere Transcribe 2.0 Nano (912 MB) for video/audio input
```

> **What's New in `v0.3.5` (`0.3.x` Multi-Format Wave)**:
> - **Native MacBook Notch Live HUD (`oxil notch`)**: Pure Swift AppKit + CoreAnimation HUD (`~330 KB`, bundled in Homebrew, zero macOS permissions) showing live decode `tok/s`, batch count, prefill progress, `HotLive` TTFT, `TQ4` KV cache, sparkline, RAM, and OXIL swap delta. Simulates a clean top-glued notch matching menu bar height on external monitors, Mac Studio, and Mac mini too.
> - **Universal Dense GGUF v3 + FP8 + `model.language_model.*` (`v0.3.4` - `v0.3.5`)**: Zero-copy GGUF (`Q5_K` + all 13 GGML quants, embedded tokenizer, MLX `DFlash2` pairing) across 7 dense families (`Muse Glimmer 1.5`, `Qwen3`, `Llama`, `Gemma3`, `Mistral`), FP8 E4M3 safetensors, VL MLX prefix support (`#89` by Daniel Fontes), and zero-copy mmap preservation for `OXIL_UNIV_DFLASH_NO_QUANT=1` (`#87`).
> - **M5/M6+ Metal 4 NAX & Multi-Agent Batching (`v0.3.4`)**: Specialized Metal 4 NAX affine QGEMM kernels (`direct-metal4-nax` visible in `/health`), auto-quantized dense `DFlash2` Q8/Q4 with fused QKV, plus `HotSessionPool` checkout, Decode-First prefill, and `B>=3` `DFlash2` guard in `BatchScheduler`.
> - **Native Zero-Copy GGUF v3 (`Mistral 5 Nano 95B`)**: Direct `mmap` loading (`691 ms` cold load, `72.3 MiB` owned RAM, `cos = 0.999976`, `32/32` bit-exact vs `llama.cpp`), **M5 NAX GGML MoE prefill**, lossless **adaptive MTP + SAM**, and **`ISTA-DASLab` GSQ-RCO `IQ3_S`** (`3.25 bpw`, `38.34 GB` GPU, **`99.9%` recovery** for 48-64 GB Macs; `IQ2_S` `32.4 GB`, `IQ2_XXS` `26.5 GB` for 36 GB Macs).
> - **Multi-Format Live Leaderboard & Agent Launchers**: `oxil bench --eval --share` tags `model_format` (`GGUF`, `FITQ`, `MLX`, `Native`) on [`oxil.dev/leaderboard`](https://oxil.dev/leaderboard), alongside one-command launches for Claude Code (`oxil launch claude`), Mistral Vibe (`oxil vibe`), OpenCode (`oxil code`), Codex (`/v1/responses`), and Pi (`oxil pi`).

*(You can also download manually with `hf download` or switch between any local `GGUF`, `FITQ`, or `MLX` checkpoint (`Mistral 5`, `Qwen4`, `Muse Glimmer 1.5`, `Qwen3`) via `oxil models use <name>`. Share your verified Apple Silicon numbers via `oxil bench --eval --share` to [oxil.dev/leaderboard](https://oxil.dev/leaderboard) or in [GitHub Discussions](https://github.com/zach0028/oxil/discussions)!)*

### 2. Launch agents, inspect, ask & benchmark

`oxil` auto-discovers downloaded `Qwen4` checkpoints (and optional `DFlash2`) in `~/models` and `~/.lmstudio/models`, starts `oxil-server` detached in the background, and wires your coding agent in one command:

```bash
oxil launch list              # inspect installed agents & apps
oxil launch claude            # Claude Code (native Anthropic /v1/messages + ToolSearch)
oxil vibe ~/my-project        # Mistral Vibe (or: oxil launch vibe)
oxil code ~/my-project        # OpenCode (or: oxil launch opencode)
oxil launch open-webui        # Open WebUI on http://127.0.0.1:3000

oxil ask "Explain Rust Pin in 3 lines"     # streaming CLI prompt (or --image / piped stdin)
oxil models                   # list local checkpoints, size, vision/MTP caps
oxil models use oq4e          # switch checkpoint & restart server cleanly
oxil config                   # view & edit model, cache, and sampling defaults
oxil cache                    # NVMe HYPIC SSD cache usage (`oxil cache clear --restart`)
oxil status --watch           # live refreshing RAM / GPU / telemetry TUI dashboard
oxil notch                    # native macOS notch live HUD (`--active-only`, `oxil notch stop`)
oxil bench --eval --share     # speed + 4 verified quality gates + opt-in oxil.dev/leaderboard submit
oxil bench --long             # adaptive 32K-256K TQ4 long-context + NIAH + HotSession card (or --context 128k)
oxil quantize <in> <out> --dry-run # Metal 4 GPU FITQ+LDLQ (`48gb`) / Q3-Mixed (`q3`) quantizer CLI
oxil stats                    # TTFT, decode tok/s, hot-session hit rate
oxil upgrade                  # check GitHub Releases & upgrade Homebrew install (restarts server)
oxil stop                     # graceful shutdown + NVMe SSD cache flush
```

#### Native macOS Notch Live HUD (`oxil notch`)

Monitor your local model directly from the top of your screen without keeping a terminal open. `oxil-notch` is a `~330 KB` zero-dependency Swift AppKit binary bundled in Homebrew that requires zero macOS permissions. On Mac Studio, Mac mini, non-notch MacBooks, and external displays, it automatically simulates a clean top-glued notch matching macOS menu bar height.

```bash
oxil notch                    # start the notch HUD attached to local oxil-server
oxil notch --active-only      # hidden when idle, appears automatically during generation
oxil notch --screen built-in  # lock to built-in MacBook notch when using an external display
oxil notch status             # check running PID and tracked /health endpoint
oxil notch stop               # close the notch HUD cleanly (or click "Quit" inside the HUD)
```

### 3. Inspect & customize defaults (`oxil config`)

When an API client omits reasoning or sampling fields (common in Hermes, Cline, Claude Code, OpenWork, and chat UIs), `oxil-server` automatically applies the official architecture defaults instead of greedy or unpenalized non-thinking decoding:
- **Qwen4**: `reasoning_effort=high`, `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0` by default (official Thinking Mode); when thinking is explicitly disabled (`enable_thinking: false`, `reasoning_effort: "off"`, or `oxil config set reasoning off`), OXIL automatically applies Qwen4's official Non-Thinking preset **`temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`** to eliminate repetition and tool-read loops.
- **Mistral 5 Nano**: `reasoning_effort=high`, `temperature=1.0, top_p=1.0, min_p=0.005, top_k=0` (and clean `[THINK][/THINK]` when `enable_thinking: false` / `reasoning_effort: "off"`).
- **Universal (`Muse Glimmer 1.5`, `Qwen3`, etc.)**: `reasoning_effort=high` + checkpoint `generation_config.json` sampling defaults.
- Passing an explicit `"temperature": 0.0` (deterministic benchmarks) or an explicit `"presence_penalty": 0.0` in a request is always honored verbatim.

Persist your preferred model path, cache budget, or sampling defaults in `~/.config/oxil/config.json` (precedence: CLI flags > `OXIL_*` env > `config.json` > auto defaults):

```bash
oxil config                                # show all keys, effective values (incl. auto PLE), and source
oxil config set model_dir ~/models/Qwen4-35B-A3B-MLX-4bit
oxil config set ple_offload auto           # auto (mmap <= 40 GB, ram > 40 GB) | ram | mmap
oxil config set vision auto                # auto/lazy (-893 MB at boot, loads on first image) | eager | off
oxil config set no_mtp true                # optional: DFlash2-only mode (-0.5..1.6 GiB RAM, peak code speed)
oxil config set reasoning off              # default: high; `off` auto-applies Qwen4 presence_penalty=1.5
oxil config set presence_penalty 1.5       # override default presence_penalty (range: -2.0..2.0)
oxil config set kv_quant tq4               # tq4 | bf16
oxil config set ssd_max_gb 64              # NVMe cache cap
oxil config set check_updates true         # optional: opt-in daily GitHub Releases check (offline by default)
oxil config unset reasoning                # revert one key to auto default
oxil config reset                          # clear ~/.config/oxil/config.json
```

> **Privacy & updates (offline by default)**: `oxil-server` makes zero outbound network calls. By default, `oxil` CLI also makes zero background update requests — run `oxil upgrade` (or `oxil upgrade --check`) whenever you want, or enable optional daily notifications via `oxil config set check_updates true` (single anonymous `HEAD` to GitHub Releases, zero telemetry, always disabled when `OXIL_NO_UPDATE_CHECK=1`, `DO_NOT_TRACK=1`, or `CI` is set). You can also click **Watch -> Custom -> Releases** on GitHub for release emails.

Run `oxil restart` after changing saved defaults so the background server picks them up.

Or run `oxil-server` directly in the foreground:

```bash
./target/release/oxil-server \
  --model-dir ~/models/Qwen4-35B-A3B-MLX-4bit \
  --dflash-dir ~/models/Qwen4-35B-A3B-Dflash2 \
  --kv-quant tq4 \
  --ssd-cache-dir ~/.cache/oxil-hypic \
  --host 127.0.0.1 --port 8080
```

`--memory-ceiling-gib` and the `HotSessionPool` RAM budget auto-scale to your Mac's unified memory via `sysctl hw.memsize` (reserving `min(15%, 16 GiB)` for macOS). Pass `--memory-ceiling-gib <GiB>` to override manually.

Verify health:

```bash
curl -s http://127.0.0.1:8080/health | jq
```

---

## Works with Your Agents & Desktop Apps

One command starts `oxil-server` in the background (if stopped), bypasses corporate `HTTP_PROXY` for loopback traffic, and connects the tool without clobbering your existing setup. Tools that write a config file (`opencode`, `vibe`, `openclaw`, `hermes`) back up your original file once and restore it cleanly via `oxil disconnect <tool>`.

### Coding Agents

| Tool | Command | How it connects |
|---|---|---|
| **Claude Code** | `oxil launch claude` | Native Anthropic `/v1/messages` + `count_tokens` + `ToolSearch` (`defer_loading`) + adaptive thinking |
| **Codex / OpenAI Responses** | `http://127.0.0.1:8080/v1/responses` | Native OpenAI Responses API SSE (streaming reasoning, tool calls, strict `response.failed` propagation) |
| **Mistral Vibe** | `oxil vibe ~/my-project` | Syncs `~/.vibe/config.toml` (`oxil` / `oxil-fast` / `oxil-max`, vision, 200K compact, `$0.00`) + backup |
| **Pi Coding Agent** | `oxil pi ~/my-project` | Native Pi launcher with full reasoning & streaming tool-calling support |
| **GitHub Copilot CLI** | `oxil launch copilot` | BYOK env vars (`COPILOT_PROVIDER_BASE_URL`, `COPILOT_MODEL`, vision + 1M context auto-detected) |
| **OpenCode** | `oxil code ~/my-project` | Auto-configures `opencode.json` (1M context, vision, thinking variants) + backup |
| **OpenCode Desktop** | `oxil launch opencode-desktop` | Syncs `opencode.json` + opens `OpenCode.app` |
| **Aider** | `oxil launch aider` | OpenAI `/v1` with `--edit-format diff` and `--set-env` overrides (env-only) |
| **OpenClaw** | `oxil launch openclaw` | Registers `models.providers.oxil` via `openclaw config` + backup |
| **Hermes Agent** | `oxil launch hermes` | Configures `model.*` via `hermes config` + backup |
| **Cline** | `oxil launch cline` | Isolated profile under `~/.cache/oxil/cline` (`--config` / `CLINE_DIR`) |
| **Kilo Code** | `oxil launch kilo` | Isolated `KILO_CONFIG` under `~/.cache/oxil/kilo.json` |
| **OpenHands** | `oxil launch openhands` | OpenAI `/v1` via `--override-with-envs` (env-only) |

### Desktop Chat Apps, Web UIs & Editors

| Tool | Command | How it connects |
|---|---|---|
| **OpenWork** | `oxil launch openwork` | Syncs OpenCode provider config + opens `OpenWork.app` |
| **Open WebUI** | `oxil launch open-webui` | Launches `open-webui serve` on port `3000` wired to `OPENAI_API_BASE_URL` |
| **Cherry Studio** | `oxil launch cherry-studio` | Starts `oxil`, prints provider fields, opens `Cherry Studio.app` |
| **Msty** | `oxil launch msty` | Starts `oxil`, prints provider fields, opens `Msty.app` |
| **VS Code Copilot / Roo / Continue / Zed / JetBrains** | `oxil launch editor` *(or `vscode`)* | Prints ready-to-paste OpenAI & Anthropic endpoint settings (1M context) |

`oxil launch list` reports installed/connected status for every tool above, `--dry-run` prints the exact command and environment without launching, and `oxil disconnect <opencode|vibe|openclaw|hermes>` restores your original config.

*(Verified live end-to-end on real tasks with `Qwen4-35B-A3B-MLX-4bit` on M1 Max 64 GB: **Claude Code** multi-turn `Write` + `Bash` tool calls, **OpenCode** `Write` + `Bash` tool calls + `disconnect`, **Aider** `diff` file creation, **OpenClaw** & **Hermes** config connect + exact backup restore, and **Open WebUI** live startup on port `3000`. Use `oxil --port 8081 launch ...` to pass `oxil` server options before `launch` without colliding with agent flags.)*

<details>
<summary>Manual OpenCode JSON configuration (if you prefer editing <code>~/.config/opencode/opencode.json</code> by hand)</summary>

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "oxil": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "OXIL (Local Metal)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "oxil-local"
      },
      "models": {
        "Qwen4-35B-A3B-MLX-4bit": {
          "name": "Qwen4-35B-A3B (OXIL TQ4+DFlash2)",
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "attachment": true,
          "reasoning": true,
          "limit": { "context": 1048576, "output": 65536 },
          "variants": {
            "off":   { "reasoningEffort": "none",  "reasoning_effort": "off",   "enable_thinking": false, "temperature": 0.7, "top_p": 0.8,  "top_k": 20, "presence_penalty": 1.5 },
            "low":   { "reasoningEffort": "low",   "reasoning_effort": "low",   "enable_thinking": true,  "temperature": 1.0, "top_p": 0.95, "top_k": 20 },
            "high":  { "reasoningEffort": "high",  "reasoning_effort": "high",  "enable_thinking": true,  "temperature": 1.0, "top_p": 0.95, "top_k": 20 },
            "xhigh": { "reasoningEffort": "xhigh", "reasoning_effort": "xhigh", "enable_thinking": true,  "temperature": 1.0, "top_p": 0.95, "top_k": 20 }
          }
        }
      }
    }
  }
}
```

</details>

<details>
<summary>VS Code GitHub Copilot (<code>github-copilot-llm-gateway</code>, full 1M context)</summary>

OXIL serves `Qwen4-35B-A3B` at its full `1,048,576` (`1M`) context natively and advertises `context_length`, `max_model_len`, and `context_window` on `GET /v1/models`. If your gateway still falls back to `262K` (`262144`), add an explicit entry in VS Code `settings.json` matching the model ID returned by `curl -s http://127.0.0.1:8080/v1/models`:

```json
{
  "github.copilot.llm-gateway.modelContextWindows": {
    "Swift-Qwen4-35B-A3B-MLX-4bit": 1048576
  }
}
```

Run `oxil launch editor` to print your active Base URL, model ID, and exact context window.

</details>

---

## Multimodal API Examples

### Photo (OpenAI `/v1/chat/completions`)

```bash
IMG_B64="$(base64 -i screenshot.png | tr -d '\n')"
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"qwen4\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,${IMG_B64}\"}},
        {\"type\": \"text\", \"text\": \"Summarize the error shown in this screenshot.\"}
      ]
    }]
  }" | jq -r '.choices[0].message.content'
```

### Video (OpenAI `/v1/chat/completions`)

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "video_url", "video_url": {"url": "/absolute/path/to/clip.mp4"}},
        {"type": "text", "text": "Describe what happens in chronological order."}
      ]
    }]
  }' | jq -r '.choices[0].message.content'
```

### Audio & Video-with-Audio (Native Metal 4 `Cohere Transcribe 2.0 Nano`)

Pull the `912 MB` ASR model once (`oxil models pull transcribe-nano`, `0 MiB` idle RAM): `video_url` clips automatically extract both frames and speech transcripts, and `input_audio` works across Qwen4, Mistral 5, and Muse Glimmer:

```bash
WAV_B64="$(base64 -i voice_note.wav | tr -d '\n')"
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"mistral5\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"input_audio\", \"input_audio\": {\"data\": \"${WAV_B64}\", \"format\": \"wav\"}},
        {\"type\": \"text\", \"text\": \"List the action items mentioned in this recording.\"}
      ]
    }]
  }" | jq -r '.choices[0].message.content'
```

Anthropic `/v1/messages` also natively supports `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}`, adaptive/extended thinking, `/v1/messages/count_tokens`, and `tool_use` / `tool_result`. Local filesystem media paths are permitted only on loopback (`127.0.0.1` / `::1`) unless `--allow-local-media` is explicitly passed.

---

## Reproduce Our Numbers

All verification scripts use Python's standard library only (zero third-party packages) against a running `oxil-server`:

```bash
# 1. One-command Apple Silicon benchmark card (native CLI or Python script; post via Hardware Benchmark issue)
oxil bench --markdown          # or: python3 scripts/bench_mac.py

# 2. Official 164-problem OpenAI HumanEval pass@1 + live tok/s
python3 scripts/verify_quality.py --humaneval --max-tokens 512 --temperature 0.0
python3 scripts/verify_quality.py --humaneval --reasoning-effort xhigh \
  --temperature 1.0 --top-p 0.95 --top-k 20 --seed 42 --max-tokens 8192

# 3. Exact FP32 KLD (TQ4 vs BF16) + bit-exact DFlash2 parity via oxil-bench
python3 scripts/verify_quality.py --kld \
  --model-dir ~/models/Qwen4-35B-A3B-MLX-4bit \
  --dflash-dir ~/models/Qwen4-35B-A3B-Dflash2

# 4. Formal sustained thermal soak benchmark (Darwin kernel thermal pressure + minute curve)
python3 scripts/bench_thermal_soak.py --duration-mins 10 --max-tokens 450
```

---

## Workspace & Quality Gate

```text
oxil/
├── crates/
│   ├── oxil-metal/     # Pure Direct Metal 3/4 runtime & shaders (Qwen4 decode + Mistral 5 + Universal + Cohere ASR + FITQ GPU)
│   ├── oxil-backend/   # C++20 cxx bridge to libmlx + custom Metal kernels
│   ├── oxil-kv/        # HYPIC-Qwen4 & M5S1 NVMe mmap stores, DriftGuard, Blake3 LRU tier
│   ├── oxil-models/    # Qwen4, Mistral 5 (GDP/DSA/MoE/ViT/MTP/Tekken), Universal (Glimmer/Qwen3), Cohere ASR + FITQ LDLQ
│   ├── oxil-engine/    # Continuous-batching worker (B=1..32), HotSessionPool, grammar constraints, Darwin RAM guard
│   ├── oxil-server/    # Axum HTTP server (OpenAI + Anthropic /v1/messages SSE, tool calls, vision/video/audio)
│   ├── oxil-cli/       # Unified `oxil` CLI (`doctor`, `setup`, `models`, `quantize`, `bench --eval --share/--long`, `launch`)
│   └── oxil-bench/     # Reproducible parity, KLD, needle, batching, FITQ encoder, and roofline harness
└── scripts/            # bench_mac.py, verify_quality.py, bench_thermal_soak.py, oxil
```

```bash
make check
```

Runs `cargo fmt --check`, `./scripts/check_line_limits.sh` (warns `> 400`, blocks `> 800` lines outside `tests/`), `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.

---

## Roadmap & Documentation

- **Planned next**:
  1. Expanding the Universal Direct Metal 4 runtime to additional MoE and MLA architectures (`DeepSeek` MLA, `Llama 4`, `Gemma 3`) — see [Adding a New Model Architecture](CONTRIBUTING.md#adding-a-new-model-architecture).
  2. HYPIC NVMe SSD persistence on the Universal Direct Metal 4 runtime (`B=1..32` continuous batching & 4-slot `HotSessionPool` / `HotFork` shipped in `v0.2.0`).
  3. Lightweight QSA-only persistence for `< 1K` intermediate chat turns so interleaved multi-turn conversations maintain an unbroken `ExactPrefixBoundary` SSD chain across cold restarts.
  4. Native Apple M5+ NAX `FITQ` trellis decode kernels and extended long-context `MMLU-Pro`/`AIME` automated regression harnesses.
- **Website & Docs**: [oxil.dev](https://oxil.dev) · [Benchmarks](https://oxil.dev/benchmarks) · [Mac Leaderboard](https://oxil.dev/leaderboard) · [Mac Compatibility](https://oxil.dev/compatibility) · [Community Reports](https://oxil.dev/community) · [Direct Metal 3/4 Engine Notes](docs/DIRECT_METAL_ENGINE.md) · [Architecture & Metal Engineering Guide](docs/ARCHITECTURE.md) · [ADR 0001: Adaptive Dual-Drafter](docs/adr/0001-adaptive-dual-drafter-dflash2-mtp.md) · [ADR 0002: PLE Offload & Hardware Profiles](docs/adr/0002-ple-mmap-offload-and-hardware-profiles.md) · [ADR 0003: FITQ Trellis Engine](docs/adr/0003-universal-fitq-trellis-engine.md) · [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [License (Apache-2.0)](LICENSE)
