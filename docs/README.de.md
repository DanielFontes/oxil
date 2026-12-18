[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | **Deutsch** | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Low-Level LLM- und VLM-Inferenz-Engine für Apple Silicon" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.1.9: Lokale Rust- und Direct-Metal-4-Inferenz-Engine für Apple Silicon (M1 bis M6).</strong><br />
  Kein Python · Eigenständiges Native-Binary · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="../README.md">Vollständige englische README</a>
</p>

---

## Warum OXIL

Lokale Coding-Agenten mit sehr langem Kontext (`Claude Code`, `OpenCode`, `Aider`, `Cline`) stoßen auf Macs mit 24 GB bis 512 GB Unified Memory schnell an drei Grenzen: unquantisierte KV-Caches zwingen macOS in den Swap, Bearbeitungen mitten im Repository oder Server-Neustarts lösen minutenlange Neuberechnungen aus, und generische Graph-Engines lassen wertvolle Metal-Bandbreite ungenutzt.

OXIL löst alle drei Engpässe nativ in Rust mit handgeschriebenen Direct-Metal-4-Kernels: Metal-4-Queues und persistente Residency-Sets sind auf M1 bis M6 standardmäßig aktiv, `TQ4` 4-Bit-KV-Caching hält 524K–1M Live-Kontext auf 64 GB ohne Swap, und `HotSessionPool`, `HYPIC`-Stitching sowie `NVMe-SSD`-Kaltstart-Wiederherstellung machen lokale Agenten alltagstauglich schnell.

## Schnellstart in 3 Befehlen

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q3   # oder für Qwen4: oxil models pull swift-qwen4
oxil launch claude             # alternativ: oxil code .  |  oxil bench --long
```

> `oxil models pull` aktiviert heruntergeladene Checkpoints automatisch (bei Qwen4 inklusive `DFlash2`-Draft-Modell). `oxil launch` und `oxil code` starten `oxil-server` im Hintergrund und konfigurieren den Agenten automatisch.

## Mistral 5 Nano (95B-A7B, reines Direct Metal 4) — gemessene Werte

Live gemessen auf einem **Apple M1 Max 64 GB (2021, macOS 27, ohne `libmlx`, integrierter `MTP depth=3`-Head, `kv=tq4`)** mit [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP) (`44.17 GiB`):

| Messpunkt (M1 Max 64 GB, reines Direct Metal 4) | Messwert | Vergleich / Speicher |
| :--- | :---: | :--- |
| Decode `B=1` (`thinking=off`) | **`61.1 tok/s`** | `310 ms` TTFT, `0` unnötige Think-Tokens |
| Decode `B=1` (`thinking=on`, `MTP depth=3`) | **`42.2 - 52.3 tok/s`** | Integriertes verlustfreies `MTP`-Speculative-Decoding |
| Continuous Batching `B=8` (parallele Agenten) | **`83.7 tok/s`** | `0 MB` Swap (`B=4`: `78.8 tok/s`) |
| Kaltstart-Ladezeit (Zero-Copy `mmap`) | **`1.24 s`** | **`14x`** schneller als Python MLX |
| `16K` Cold Prefill (`T=512` Grouped MMA) | **`223.3 tok/s`** | **`7.9x`** schneller als Python MLX |
| `128K` Kontext (`131,211` tok, NIAH `2/2`) | **`43.0 tok/s`** | Turn-2 `HotSession` **`596 ms`**, `860 MiB` KV, `0 MB` Swap |
| `268K` NVMe-SSD-Kaltneustart (`M5S1`) | **`21.5 s` TTFT** | **`83x`** vs. Kaltstart, `32.8 tok/s`, NIAH `2/2` |
| `268K` Mid-Context-Edit (`HYPIC-M5`) | **`73.6 s` TTFT** | **`24.4x`** vs. Kaltstart, `221,760` tok GPU-Stitched, `35.0 tok/s` |
| `524K` Live-NIAH (`524,194` tok, `2/2`) | **`20.6 tok/s`** | Nur **`1.85 GiB`** `TQ4`-KV, `0 MB` Swap |
| Numerische Parität vs. natives `MXFP4` | **`KL = 3.22e-7`** | `top-1` exakt identisch |

> **Hinweis zu Vision & Paketen**: `OXIL-Q3-MTP` (`44.17 GiB`, für 64-GB-Macs) ist auf Text, Code, Reasoning (`[THINK]`) und Tool Calling (`[TOOL_CALLS]`) ausgelegt und lässt die `3.11 GiB` schweren 30-Block-Vision-ViT-Gewichte bewusst weg, um maximalen RAM-Spielraum für lange Kontexte zu behalten. Für natives Vision auf 96-GB+-Macs nutzen Sie `oxil models pull mistral5-native` (`58.94 GiB` offizielles `MXFP4+FP8+ViT`). Kompakte 2-Bit- / 2.5-Bit-`FITQ`-Trellis-Pakete für 36–48-GB-Macs folgen in Kürze auf [huggingface.co/oxil-engine](https://huggingface.co/oxil-engine).

## Qwen4 35B-A3B (Direct Metal 4 Standard auf M1–M6) — gemessene Werte

Gemessen auf demselben **M1 Max 64 GB (`Swift-Qwen4-35B-A3B-MLX-4bit` + `DFlash2` + `TQ4`)**:

| Messpunkt (M1 Max 64 GB, Direct Metal 4) | Messwert | Hinweise |
| :--- | :---: | :--- |
| Coding Greedy Decode (`oxil bench`) | **`111.3 tok/s`** | **`+45 %`** gegenüber `v0.1.7` |
| Solo-Peak-Durchsatz | **`181.0 tok/s`** | Direct Metal 4 `L<=16` verlustfreie Spekulation |
| Continuous Batching `B=8` gesamt | **`187.5 tok/s`** | `33.3 GiB` RAM, `0 MB` Swap |
| Apple10 M5 NAX vereinheitlicht | **`22` NAX-Kernels** | Volle `4 / 6 / 8-bit` Affine-Abdeckung |
| `500K` NVMe-SSD-Kaltstart-Resume | **`3.3 s`** | **`307x`** schneller als Kaltstart |
| `~1M` (`986.4K`) NVMe-SSD-Kaltstart-Resume | **`24.1 s`** | **`84x`** schneller, `43.2 GB` RAM live |
| `Esc`-Abbruch & Rewind bei `987K` | **`0.19 s`** | Zero-Copy-KV-Rollback, `2/2` Treffer |

## Empfehlungen nach Mac-RAM

Mit `oxil doctor` oder `oxil setup` ermittelt OXIL automatisch Chip und Unified Memory:

| Mac-RAM | Empfohlenes Qwen4-35B-Preset | Empfohlenes Mistral-5-95B-Preset | Speicherprofil |
| :--- | :--- | :--- | :--- |
| **`24 GB`** | `oxil models pull qwen4-oq2.5e` | *(kleinere Architekturen geplant)* | `PLE mmap` auto (`~14.5 GiB` Boot, `64K-128K`) |
| **`32-36 GB`** | `swift-qwen4` / `qwen4-oq3e` | *`FITQ t2` folgt in Kürze* | `PLE mmap` auto (`17.3-21.3 GiB`, `128K-1M`) |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | *`FITQ t2.5` folgt in Kürze* | `PLE mmap` (`21.3-30 GiB`, `500K-1M`) |
| **`64 GB`** | `oxil models pull swift-qwen4` | `oxil models pull mistral5-q3` | Qwen4 `32.1 GiB` RAM / Mistral 5 `44.17 GiB` ohne Swap |
| **`96-512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` | Voll im RAM, Mistral 5 inkl. 30-Block-ViT (`58.94 GiB`) |

## 14 unterstützte Coding-Agenten & Desktop-Apps

OXIL bietet sowohl natives **Anthropic `/v1/messages`** (`count_tokens`, `thinking`, `tool_use`) als auch **OpenAI `/v1/chat/completions`** mit voller Steuerung der Reasoning-Stufen `off / low / medium / high / xhigh / max`:

- **CLI-Agenten**: **Claude Code** (`oxil launch claude`) · **OpenCode** (`oxil code .`) · **Aider** (`oxil launch aider`) · **Cline** (`oxil launch cline`) · **Kilo Code** (`oxil launch kilo`) · **OpenClaw** (`oxil launch openclaw`) · **Hermes Agent** (`oxil launch hermes`) · **OpenHands** (`oxil launch openhands`)
- **Desktop-Apps, Web-UIs & Editoren**: **OpenCode Desktop** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo Code / Continue** (`oxil launch editor`)

---

- **Vollständige Dokumentation & Reproduktionsskripte**: [README.md (English)](../README.md) · [Direct Metal 3/4 Engine Notes](DIRECT_METAL_ENGINE.md)
- **Website & Lizenz**: [https://oxil.dev](https://oxil.dev) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
