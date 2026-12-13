<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/oxil-banner-light.svg" />
    <img alt="OXIL — Low-level LLM engine pushing Apple Silicon to its limits." src="docs/assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>Low-level LLM &amp; VLM inference engine pushing Apple Silicon to its limits.</strong><br />
  Written in Rust + C++20 over <code>libmlx</code> with hand-written Metal kernels.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quality--verification">Quality &amp; HumanEval</a> ·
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

**OXIL** addresses all three natively on Apple Silicon: **`102-135 tok/s`** lossless coding decode, **`717 tok/s`** prefill, native **photo + video vision**, and **`~1M` (`986.4K`) live tokens inside `43.2 GB` of RAM** (with **`24.1 s`** cold server-restart NVMe SSD resume) on a 2021 Apple M1 Max (64 GB).

> **Current scope (`v0.1`)**: OXIL is built around `Qwen4-35B-A3B`'s hybrid architecture (`30` Gated DeltaNet + `10` QSA sparse attention layers, `256` experts MoE, `4`-stream Hyper-Connections, `PLE`, native `27`-block ViT + 3D M-RoPE, optional `MTP`, and optional `DFlash2` block-diffusion drafting). Single-stream GPU execution with a 4-slot concurrent `HotSessionPool`. Multi-architecture support (`Qwen3`, `Llama`, `DeepSeek` MLA) and continuous batching are on the roadmap — contributors welcome.

---

## Benchmarks

All numbers below were measured sequentially on the same **2021 Apple M1 Max (64 GB unified memory, 400 GB/s bandwidth, macOS, `libmlx 0.32.5`)**. Community benchmark reports on M2 / M3 / M4 / M5 / M6+ Max and Ultra Macs are welcome via [`scripts/bench_mac.py`](scripts/bench_mac.py).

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
| Speculative decode parity (`DFlash2` & `MTP`) | **`129/129` bit-exact** (greedy) · Leviathan exact (`TVD < 0.005`) | `109.2 - 132.4 tok/s` (`1.88 - 2.18x`) | `scripts/verify_quality.py --kld` |
| Long-context KV & cache KLD vs BF16 | `0.000` (short) · `0.053` (`16K` `TQ4`) · `0.070` (`Quest >131K`) · `0.005` (`500K` SSD) | `21/21` exact through EOS at `131K` · `5/5` needles at `986.6K` | `oxil-bench qwen4 --compare-bf16` |
| 10-Min Continuous Thermal Soak (16" M1 Max, 0 ms idle, 62×450 tok + 5×15K prefill) | Darwin `Heavy (2)` steady-state plateau from min 4-10 (`-19.7%` drift vs cold) | `81.4 -> ~62 tok/s` plateau · **flat RAM `34.52 -> 34.73 GiB`** | `scripts/bench_thermal_soak.py --duration-mins 10` |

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

- **Tier 1 (`HotSessionPool` RAM)**: Retains up to 4 concurrent `OpenCode` sessions/sub-agents hot in RAM (auto-sized `10%` of system RAM, `[4..32] GiB`), parks sessions during title side-calls, keeps a 4-checkpoint rewind ring (`0` KV copy) for `< 1 ms` `Esc` recovery, and caches per-turn tokens (`10x` faster tokenization).
- **Tier 2 (`HYPIC-Qwen4`)**: Composes `Gated DeltaNet` states algebraically (`M_full = M_seam @ M_body`) on long half-life heads, shifts Pre-RoPE QSA keys (`EPIC` `LegoLink` `w = 64` seam), and enforces fail-closed `DriftGuard`.
- **Tier 3 (`NVMe SSD Store`)**: Streams `.safetensors` chunks asynchronously with zero-copy `mmap`, parallel `Blake3` checks, adaptive chunking, and strict `--ssd-max-gb` LRU eviction.
- **Custom Metal Core**: `TurboQuant TQ4` (`Block-H64` Walsh-Hadamard + Lloyd-Max 4-bit, `6.20 MB / 1K` total KV + index), 2-stage `Quest-RoPE` Cauchy-Schwarz sparse attention, adaptive lossless `DFlash2` (`L = 8`) <-> `MTP` / `L = 1` switching, 64-bin GPU top-k logit pruning, and hand-written `HC L=8`, `GDN`, `Q6 lm_head`, and `MoE` Metal kernels.

---

## Quickstart

### Hardware Requirements & Recommended Models

- **OS & Silicon**: **macOS 14+ on Apple Silicon** (M1 / M2 / M3 / M4 / M5 / M6+)
- **Runtime**: **`libmlx`** (`brew install mlx`, installed automatically by Homebrew or `install.sh`), optional **`ffmpeg`** (`brew install ffmpeg`, for `video_url` inputs); Rust `1.88+` is only needed when building from source
- **Full Fused Metal Acceleration**: OXIL's custom Metal `MoE` and `Hyper-Connection` decode kernels accelerate **all MLX affine bit-widths (`2`, `3`, `4`, `5`, `6`, `8`-bit)** including mixed `gate_up`/`down` checkpoints (`oQ2.5e`, `oQ3e`, `oQ6e`, `Swift 6-bit`, or any HF `org/repo` such as `unsloth 4b/5b`), paired with automatic NVMe PLE offload (`-8.3` to `-21.5 GiB` RAM depending on bit-width, **`-10.7 GiB` on 4-bit**, **`KL = 0.000` bit-exact**) on `<= 40 GB` Macs.

#### Recommended Models by Mac RAM *(all verified, ungated, non-uncensored MLX checkpoints)*

| Mac RAM | Profile (`oxil setup`) | Primary Recommended Model | Est. Boot RAM | PLE Mode | Pull Preset & Alternatives |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`96–128 GB+`**<br>*(Mac Studio / Ultra / M2–M4 Max MBP)* | `studio` | [`mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp`](https://huggingface.co/mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp)<br>*Near-lossless 8-bit + Vision + MTP, 500K–1M exact `TQ4`* | `~59 GiB` | `ram` | `oxil models pull swift-qwen4-8bit`<br>Alt: `swift-qwen4-6bit` (`~45 GiB`) or `swift-qwen4` (`~2×` tok/s) |
| **`64 GB`**<br>*(M1–M4 Max)* | `full` | [`ukisai/Swift-Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit)<br>*Peak speed (`~90–135 tok/s`), 500K–1M exact, 4-slot pool* | `~33 GiB` | `ram` | `oxil models pull swift-qwen4`<br>6-bit: `swift-qwen4-6bit` + `oxil config set ple_offload mmap` (`~30 GiB`)<br>8-bit: `swift-qwen4-8bit` + `oxil config set ple_offload mmap` (`~37 GiB`) |
| **`48 GB`**<br>*(M3/M4 Pro/Max)* | `high` | [`ukisai/Swift-Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit)<br>*4-bit bit-exact (`KL = 0`), 500K–1M exact `TQ4`, safe w/ IDE* | `21.3 GiB`<br>*(measured)* | `mmap` | `oxil models pull swift-qwen4 && oxil config set ple_offload mmap`<br>6-bit: `swift-qwen4-6bit` w/ `mmap` (`~30 GiB`)<br>Zero SSD: `swift-qwen4` w/ `ram` (`~33 GiB`, 64K–128K) |
| **`32–36 GB`**<br>*(M1–M4 Pro/Max)* | `balanced` | [`ukisai/Swift-Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit)<br>*4-bit bit-exact (`86–102.6 tok/s` warm / `65.3` cold), 64K–128K (`32K–64K` on 32 GB)* | `21.3 GiB`<br>*(measured)* | `auto`<br>(`mmap`) | `oxil models pull swift-qwen4`<br>Base + MTP: `qwen4-oq4e` (`~21.5 GiB`)<br>256K–1M exact: `qwen4-oq3e` (`~17.5 GiB`) |
| **`24 GB`**<br>*(Air / mini / M4 Pro)* | `compact` | [`mlx-community/Qwen4-35B-A3B-3bit-text`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit-text)<br>*Clean 3-bit text-only (no ViT overhead), 32K–64K exact* | `~14.8 GiB` | `auto`<br>(`mmap`) | `oxil models pull qwen4-3bit-text`<br>More ctx + MTP: `qwen4-oq2.5e` (`~14.5 GiB`, 64K–128K) |
| **`< 24 GB`**<br>*(8 / 16 / 18 GB)* | `edge` | *Smaller `4B–14B` native MLX architectures planned for `v0.2`* | `4–10 GiB` | — | See [ADR 0002](docs/adr/0002-ple-mmap-offload-and-hardware-profiles.md) |

*(Est. Boot RAM includes ~0.5–1.0 GiB MLX runtime overhead above weights. Add `oxil models pull dflash2` (`~0.79 GB`) on 36 GB+ Macs, or 24–32 GB when RAM headroom allows, for lossless ~2× speculative decode.)*

### 1. Install `oxil` & pull a supported MLX checkpoint

**Prebuilt macOS arm64 binary (fastest, no Rust/Xcode required):**

```bash
# Option A: Homebrew (installs libmlx + oxil + oxil-server automatically)
brew install zach0028/oxil/oxil

# Option B: One-line installer (downloads SHA-256 verified release tarball to ~/.local/bin)
curl -fsSL https://raw.githubusercontent.com/zach0028/oxil/main/scripts/install.sh | sh
```

**Or build from source:**

```bash
brew install mlx
git clone https://github.com/zach0028/oxil.git && cd oxil
make install          # builds & installs `oxil` + `oxil-server` to ~/.local/bin
```

**Then inspect your Mac's memory profile and pull a matched checkpoint (`oxil models pull` activates it automatically):**

```bash
oxil doctor                     # chip, unified RAM, libmlx, checkpoints, and 3-choice Memory Advisor
oxil setup                      # interactive profile picker (1 / 2 / 3) tailored to your Mac's RAM
oxil models pull swift-qwen4    # or: qwen4-3bit-text, qwen4-oq3e, qwen4-oq2.5e, qwen4-oq4e, swift-qwen4-6bit, swift-qwen4-8bit
oxil models pull dflash2        # optional DFlash2 draft model (~0.79 GB, ~2x lossless decode)
```

> **Recommended for coding agents (`OpenCode`, `Claude Code`, `OpenWork`)**: OXIL natively supports **[`ukisai/Swift-Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit)** (`-54%` median thinking tokens, `+7pp` Terminal-Bench 2.1, native Vision + bundled BF16 `MTP` + `DFlash2` dual-drafter in one checkpoint — where stock `mlx-lm` cannot load `qwen4_moe` yet). Pull it directly with `oxil models pull swift-qwen4 && oxil models pull dflash2`.

*(You can also download manually with `hf download` or switch between any local `qwen4_moe` MLX checkpoint such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` via `oxil models use <name>`. Share your M1/M2/M3/M4/M5/Ultra `oxil bench --markdown` numbers in [GitHub Discussions](https://github.com/zach0028/oxil/discussions)! GGUF is not supported.)*

### 2. Launch agents, inspect, ask & benchmark

`oxil` auto-discovers downloaded `Qwen4` checkpoints (and optional `DFlash2`) in `~/models` and `~/.lmstudio/models`, starts `oxil-server` detached in the background, and wires your coding agent in one command:

```bash
oxil launch list              # inspect installed agents & apps
oxil launch claude            # Claude Code (native Anthropic /v1/messages)
oxil code ~/my-project        # OpenCode (or: oxil launch opencode)
oxil launch open-webui        # Open WebUI on http://127.0.0.1:3000

oxil ask "Explain Rust Pin in 3 lines"     # streaming CLI prompt (or --image / piped stdin)
oxil models                   # list local checkpoints, size, vision/MTP caps
oxil models use oq4e          # switch checkpoint & restart server cleanly
oxil config                   # view & edit model, cache, and sampling defaults
oxil cache                    # NVMe HYPIC SSD cache usage (`oxil cache clear --restart`)
oxil status --watch           # live refreshing RAM / GPU / telemetry TUI dashboard
oxil bench --markdown         # standardized Apple Silicon benchmark card (or --quick)
oxil stats                    # TTFT, decode tok/s, hot-session hit rate
oxil stop                     # graceful shutdown + NVMe SSD cache flush
```

### 3. Inspect & customize defaults (`oxil config`)

When an API client omits sampling fields (common in Claude Code, OpenWork, and chat UIs), `oxil-server` applies the official `Qwen4-35B-A3B` defaults instead of greedy decoding: `temperature=1.0, top_p=0.95, top_k=20` with thinking enabled, and `temperature=0.7, top_p=0.8, top_k=20` when thinking is off. Passing an explicit `"temperature": 0.0` in a request (e.g., deterministic benchmarks) is always honored.

Persist your preferred model path, cache budget, or sampling defaults in `~/.config/oxil/config.json` (precedence: CLI flags > `OXIL_*` env > `config.json` > auto defaults):

```bash
oxil config                                # show all keys, effective values (incl. auto PLE), and source
oxil config set model_dir ~/models/Qwen4-35B-A3B-MLX-4bit
oxil config set ple_offload auto           # auto (mmap <= 40 GB, ram > 40 GB) | ram | mmap
oxil config set reasoning high             # off | low | high | xhigh
oxil config set kv_quant tq4               # tq4 | bf16
oxil config set ssd_max_gb 64              # NVMe cache cap
oxil config unset reasoning                # revert one key to auto default
oxil config reset                          # clear ~/.config/oxil/config.json
```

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

One command starts `oxil-server` in the background (if stopped), bypasses corporate `HTTP_PROXY` for loopback traffic, and connects the tool without clobbering your existing setup. Tools that write a config file (`opencode`, `openclaw`, `hermes`) back up your original file once and restore it cleanly via `oxil disconnect <tool>`.

### Coding Agents

| Tool | Command | How it connects |
|---|---|---|
| **Claude Code** | `oxil launch claude` | Native Anthropic `/v1/messages` + `count_tokens` + adaptive thinking (env-only) |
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
| **VS Code / Roo / Continue / Zed / JetBrains** | `oxil launch editor` | Prints ready-to-paste OpenAI & Anthropic endpoint settings |

`oxil launch list` reports installed/connected status for every tool above, `--dry-run` prints the exact command and environment without launching, and `oxil disconnect <opencode|openclaw|hermes>` restores your original config.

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
            "off":   { "reasoningEffort": "none",  "reasoning_effort": "off",   "enable_thinking": false, "temperature": 0.7, "top_p": 0.8,  "top_k": 20 },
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
│   ├── oxil-backend/   # C++20 cxx bridge to libmlx + custom Metal kernels
│   ├── oxil-kv/        # HYPIC-Qwen4 store, DriftGuard, NVMe mmap + Blake3 LRU tier
│   ├── oxil-models/    # Qwen4 GDN/QSA/MoE/PLE/ViT/MTP/DFlash2, TQ4 KV, native tokenizers
│   ├── oxil-engine/    # Single-stream Metal worker, 4-slot HotSessionPool, Darwin RAM guard
│   ├── oxil-server/    # Axum HTTP server (OpenAI + Anthropic SSE, tool calls, vision/video)
│   ├── oxil-cli/       # Unified `oxil` CLI (daemon, `doctor`, `setup`, `models`, `cache`, `ask`, `bench`, `config`, `launch`)
│   └── oxil-bench/     # Reproducible parity, KLD, needle, and roofline benchmark harness
└── scripts/            # bench_mac.py, verify_quality.py, bench_thermal_soak.py, oxil
```

```bash
make check
```

Runs `cargo fmt --check`, `./scripts/check_line_limits.sh` (warns `> 400`, blocks `> 800` lines outside `tests/`), `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.

---

## Roadmap & Documentation

- **Planned next**:
  1. Multi-architecture support (`Qwen3`, `Llama`, `DeepSeek` MLA) — see [Adding a New Model Architecture](CONTRIBUTING.md#adding-a-new-model-architecture).
  2. Continuous batching (`B > 1`) for parallel agent tool loops.
  3. Lightweight QSA-only persistence for `< 1K` intermediate chat turns so interleaved multi-turn conversations maintain an unbroken `ExactPrefixBoundary` SSD chain across cold restarts.
  4. Full `HumanEval+` (EvalPlus extended test suite) harness integration.
- **Docs**: [Architecture & Metal Engineering Guide](docs/ARCHITECTURE.md) · [ADR 0001: Adaptive Dual-Drafter](docs/adr/0001-adaptive-dual-drafter-dflash2-mtp.md) · [ADR 0002: PLE Offload & Hardware Profiles](docs/adr/0002-ple-mmap-offload-and-hardware-profiles.md) · [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [License (Apache-2.0)](LICENSE)
