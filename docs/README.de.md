[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | **Deutsch** | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Low-Level LLM- und VLM-Inferenz-Engine für Apple Silicon" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.2.0: Lokale Rust- und Direct-Metal-4-Inferenz-Engine für Apple Silicon (M1 bis M6).</strong><br />
  Reines Rust · Eigenständiges Native-Binary · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="https://oxil.dev/leaderboard">Mac-Leaderboard</a> · <a href="../README.md">Vollständige englische README</a>
</p>

---

## Warum OXIL (`v0.2.0`)

Lokale Coding-Agenten mit sehr langem Kontext (`Claude Code`, `OpenCode`, `Aider`, `Cline`) stoßen auf Macs mit 8 GB bis 512 GB Unified Memory schnell an drei Grenzen: unquantisierte KV-Caches zwingen macOS in den Swap, Bearbeitungen mitten im Repository oder Server-Neustarts lösen minutenlange Neuberechnungen aus, und generische Graph-Engines lassen Metal-Bandbreite ungenutzt.

OXIL löst alle drei Engpässe in **reinem Rust + handgeschriebenen Direct-Metal-4-Kernels**: **Mistral 5 Nano 95B ab 48 GB RAM** (`OXIL-Q2.5-FITQ-MTP`, `34.94 GiB`, `0 MB` Swap), eine neue **universelle Direct-Metal-4-Engine** (**Meta Muse Glimmer 1.5 30B + DFlash2** & **Qwen3-4B**, ohne `libmlx`), **natives Metal-4-Audio & Video-mit-Audio** (**Cohere Transcribe 2.0 Nano**, `912 MB`, `0.00% WER` EN/FR), SHA-256-geprüftes **`oxil bench --eval --share`** (`oxil.dev/leaderboard`) und das Metal-4-Quantisierungs-CLI **`oxil quantize`**.

## Schnellstart in 3 Befehlen

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q2.5   # 48 GB+ (oder mistral5-q3, swift-qwen4, glimmer-1.5, qwen3-4b)
oxil launch claude               # alternativ: oxil code .  |  oxil bench --eval --share  |  oxil bench --long
```

> `oxil models pull` aktiviert heruntergeladene Checkpoints automatisch (inklusive `DFlash2`-Draft-Modell bei Qwen4 und Glimmer 1.5). `oxil launch` und `oxil code` starten `oxil-server` im Hintergrund und konfigurieren den Agenten automatisch.

## Mistral 5 Nano (95B-A7B, reines Direct Metal 4) — gemessene Werte

Live gemessen auf einem **Apple M1 Max 64 GB (2021, macOS 27, ohne `libmlx`, integrierter `MTP depth=3`-Head, `kv=tq4`)**:

| Messpunkt (M1 Max 64 GB, reines Direct Metal 4) | `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 GB+) | `OXIL-Q3-MTP` (`44.17 GiB`, 64 GB+) | Vergleich / Speicher |
| :--- | :---: | :---: | :--- |
| Deterministische Qualität `--eval` (Code/Mathe/Tools/NIAH) | **`4/4 QUALITY VERIFIED`** | **`4/4 QUALITY VERIFIED`** | `0 MB` Swap · SHA-256-Nachweis |
| 4K-Holdout PPL & FP32 KL vs. natives `MXFP4` (`63.33 GiB`) | **`5.165` · `0.0704` KL** | `5.247` · `0.0844` KL | FITQ+LDLQ schlägt Q3 affine bei **`-9.23 GiB`** RAM |
| Offizielle `effort=max` Benchmarks (`MMLU-Pro`/`AIME25`/`GPQA-D`) | **`85.0%` / `83.3%` / `72.0%`** | — | Abgeschlossen: `88.5%` / `100%` / `92.3%` (Ref: `83%`/`88%`/`81%`) |
| Coding Decode (`oxil bench`, greedy / `temp=0.6`) | **`54.0` / `57.2 tok/s`** | **`50.4` / `50.4 tok/s`** (`61.1` off) | `Q2.5-FITQ` ist im Sampled-Modus **`+13.5%`** schneller |
| Continuous Batching `B=4` / `B=8` (parallele Agenten) | **`81.3` / `83.9 tok/s`** | **`78.8` / `83.7 tok/s`** | `0 MB` Swap (`SWARM B=3`: `69.8–70.3 tok/s`) |
| Kaltstart-Ladezeit / `16K` Cold Prefill | `2.2 s` · **`205–222.8 tok/s`** | **`1.24 s`** (`14x`) · **`223.3 tok/s`** | `7.9x` schneller als Python MLX |
| `128K` Kontext (NIAH `2/2`, `oxil bench --long`) | **`45.4–53.3 tok/s`** · **`349 ms`** T2 | **`53.2 tok/s`** (`+24%`) · **`348 ms`** T2 | Turn-2-Latenz **`-41.6%`**, `0 MB` Swap |
| `268K` NVMe SSD (`M5S1`) & Mid-Edit (`HYPIC-M5`) | `34.9 ms` `M5S1` · `1.83x` `HYPIC` | **`21.5 s` SSD (`83x`)** · **`73.6 s` HYPIC** | NIAH `2/2`, `32.8–35.0 tok/s` |
| `524K` Live-NIAH (`524,194` tok, `2/2`) | **`23.1 tok/s`** (`130.7` prefill) | **`20.6 tok/s`** (`103.1` prefill) | Nur **`1.85 GiB`** `TQ4`-KV, `0 MB` Swap |

> **Hinweis zu Vision & Paketen**: `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 GB+) und `OXIL-Q3-MTP` (`44.17 GiB`, 64 GB+) sind auf Text, Code, Reasoning und Tool Calling ausgelegt. Für natives 30-Block-Vision-ViT auf 96-GB+-Macs nutzen Sie `oxil models pull mistral5-native` (`58.94 GiB`).

## Qwen4 35B, Universelle Metal-4-Engine (`Glimmer 1.5`, `Qwen3-4B`) & Audio/Video

Gemessen auf demselben **M1 Max 64 GB (Direct Metal 4, `kv=tq4`, `0 MB` Swap)**:

| Modell / Pipeline (`v0.2.0`, M1 Max 64 GB) | Decode / Prefill | Speicher / Kontext | Qualität / Hinweise |
| :--- | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B`** (`4-bit` + `DFlash2`) | **`114.6–116.9 tok/s`** (`181` Peak, **`189.6`** `B=8`) | `1M` live (`41.4 GiB`) · `500K` SSD `3.3 s` | **`4/4 QUALITY VERIFIED`** · `128K` `68.2 tok/s` · `0.19 s` Esc |
| **`Meta Muse Glimmer 1.5 30B`** + `DFlash2` (Universal Metal 4) | **`31.6–36.7 tok/s`** (**`49.3`** `B=8`, `42.1` Tools) | `13.6 GiB` RAM · `26K`/`110K` NIAH `2/2` | **`4/4 QUALITY VERIFIED`** · `99.7%` `HotFork` · ohne `libmlx` |
| **`Qwen3-4B-4bit`** (Universal Metal 4, `< 24 GB` Macs) | **`70.6–73.4 tok/s`** (**`235.6`** `B=8`) · `313` Prefill | `2.78 GiB` RAM · `2.07 s` Boot · `106 ms` TTFT | **`4/4 QUALITY VERIFIED`** · `211 ms` Turn-2 · ohne `libmlx` |
| **`Cohere Transcribe 2.0 Nano`** (Metal-4-ASR) | **`0.48–1.42 s`** Latenz | **`0 MiB` Idle** (`912 MB` Lazy-Load) | **`0.00% WER`** (FLEURS EN/FR) · `video_url` & `input_audio` E2E |

## Empfehlungen nach Mac-RAM (`oxil doctor` / `oxil setup`)

| Mac-RAM | Empfohlenes Qwen4- / Universal-Preset | Empfohlenes Mistral-5-95B-Preset | Speicherprofil |
| :--- | :--- | :--- | :--- |
| **`8–18 GB`** | `oxil models pull qwen3-4b` (`2.8 GiB`) | — | Reines Direct Metal 4 (ohne `libmlx`, `71–73 tok/s`) |
| **`24 GB`** | `qwen4-oq2.5e` (`14.5 GiB`) oder `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` auto (`64K–128K`, `0 MB` Swap) |
| **`32–36 GB`** | `swift-qwen4` (`21.3 GiB`) oder `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` auto (`128K–1M`) |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | **`oxil models pull mistral5-q2.5`** (`34.94 GiB`) | FITQ+LDLQ `128K–524K` ohne Swap |
| **`64 GB`** | `oxil models pull swift-qwen4` (`32.1 GiB`) | `mistral5-q2.5` (`34.9 GiB`) oder `mistral5-q3` (`44.2 GiB`) | Qwen4 `1M` / Mistral 5 `524K` ohne Swap |
| **`96–512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` (`58.94 GiB`) | Voll im RAM + 30-Block-ViT |

## Coding-Agenten, GPU-Quantisierer & Mac-Leaderboard

- **14+ unterstützte Coding-Agenten & Apps** (natives Anthropic `/v1/messages` + OpenAI `/v1/chat/completions`, Reasoning-Stufen `off / low / medium / high / xhigh / max`): **Claude Code** (`oxil launch claude`) · **GitHub Copilot CLI** (`oxil launch copilot`) · **OpenCode** (`oxil code .`) · **Aider** · **Cline** · **Kilo Code** · **OpenClaw** · **Hermes** · **OpenHands** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo / Continue** (`oxil launch editor`).
- **Verifizierte Evals & Mac-Leaderboard**: `oxil bench --eval --share` prüft 4 deterministische Qualitäts-Gates und übermittelt per Opt-in einen SHA-256-signierten Bericht an [oxil.dev/leaderboard](https://oxil.dev/leaderboard) (ohne Dateipfade oder PII).
- **Lokaler Metal-4-Quantisierer**: `oxil quantize <in> <out> --preset 48gb` (oder `m5-q3-mixed`, `--dry-run` unterstützt).

---

- **Vollständige Dokumentation & Reproduktionsskripte**: [README.md (English)](../README.md) · [Direct Metal 3/4 Engine Notes](DIRECT_METAL_ENGINE.md)
- **Website & Lizenz**: [https://oxil.dev](https://oxil.dev) · [Mac-Leaderboard](https://oxil.dev/leaderboard) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
