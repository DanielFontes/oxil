[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | **Español** | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Motor de inferencia local LLM y VLM de bajo nivel para Apple Silicon" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.2.0: motor de inferencia local en Rust + Direct Metal 4 para Apple Silicon (M1 a M6).</strong><br />
  Rust puro · Binario nativo autónomo · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="https://oxil.dev/leaderboard">Ranking Mac</a> · <a href="../README.md">README completo en inglés</a>
</p>

---

## Por qué OXIL (`v0.2.0`)

Ejecutar agentes de código locales de contexto largo (`Claude Code`, `OpenCode`, `Aider`, `Cline`) en un Mac de 8 GB a 512 GB suele chocar con tres barreras: las cachés KV sin cuantizar disparan el swap de macOS, editar un archivo en medio de la conversación o reiniciar el servidor obliga a recalcular cientos de miles de tokens, y los grafos genéricos desaprovechan el ancho de banda de Metal.

OXIL resuelve los tres problemas en **Rust puro + kernels Direct Metal 4 escritos a mano**: **Mistral 5 Nano 95B desde 48 GB de RAM** (`OXIL-Q2.5-FITQ-MTP`, `34.94 GiB`, `0 MB` swap), un nuevo **motor universal Direct Metal 4** (**Meta Muse Glimmer 1.5 30B + DFlash2** y **Qwen3-4B**, sin `libmlx`), **análisis nativo Metal 4 de audio y video-con-audio** (**Cohere Transcribe 2.0 Nano**, `912 MB`, `0.00% WER` EN/FR), **`oxil bench --eval --share`** (`oxil.dev/leaderboard`), y el cuantizador GPU **`oxil quantize`**.

## Inicio rápido en 3 comandos

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q2.5   # 48 GB+ (o mistral5-q3, swift-qwen4, glimmer-1.5, qwen3-4b)
oxil launch claude               # también: oxil code .  |  oxil bench --eval --share  |  oxil bench --long
```

> `oxil models pull` activa automáticamente el modelo descargado (e incluye el borrador `DFlash2` para Qwen4 y Glimmer 1.5). `oxil launch` y `oxil code` arrancan `oxil-server` en segundo plano y configuran el agente automáticamente.

## Mistral 5 Nano (95B-A7B, Direct Metal 4 puro) — resultados medidos

Medido en vivo en un **Apple M1 Max 64 GB (2021, macOS 27, cero `libmlx`, cabezal `MTP depth=3` integrado, `kv=tq4`)**:

| Prueba (M1 Max 64 GB, Direct Metal 4 puro) | `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 GB+) | `OXIL-Q3-MTP` (`44.17 GiB`, 64 GB+) | Referencia / Memoria |
| :--- | :---: | :---: | :--- |
| Verificación de calidad `--eval` (código/mate/tools/NIAH) | **`4/4 QUALITY VERIFIED`** | **`4/4 QUALITY VERIFIED`** | `0 MB` swap · prueba SHA-256 |
| PPL 4K y KL FP32 vs `MXFP4` nativo (`63.33 GiB`) | **`5.165` · `0.0704` KL** | `5.247` · `0.0844` KL | FITQ+LDLQ supera a Q3 afín con **`-9.23 GiB`** RAM |
| Paridad oficial `effort=max` (`MMLU-Pro`/`AIME25`/`GPQA-D`) | **`85.0%` / `83.3%` / `72.0%`** | — | Completadas: `88.5%` / `100%` / `92.3%` (ref: `83%`/`88%`/`81%`) |
| Decodificación de código (`oxil bench`, greedy / `temp=0.6`) | **`54.0` / `57.2 tok/s`** | **`50.4` / `50.4 tok/s`** (`61.1` off) | `Q2.5-FITQ` es **`+13.5%`** más rápido en sampled |
| Batching continuo `B=4` / `B=8` (multiagente) | **`81.3` / `83.9 tok/s`** | **`78.8` / `83.7 tok/s`** | `0 MB` swap (`SWARM B=3`: `69.8–70.3 tok/s`) |
| Carga en frío / Prefill `16K` | `2.2 s` · **`205–222.8 tok/s`** | **`1.24 s`** (`14x`) · **`223.3 tok/s`** | `7.9x` más rápido que Python MLX |
| Contexto `128K` (NIAH `2/2`, `oxil bench --long`) | **`45.4–53.3 tok/s`** · **`349 ms`** T2 | **`53.2 tok/s`** (`+24%`) · **`348 ms`** T2 | Latencia Turno 2 **`-41.6%`**, `0 MB` swap |
| `268K` NVMe SSD (`M5S1`) y Mid-Edit (`HYPIC-M5`) | `34.9 ms` `M5S1` · `1.83x` `HYPIC` | **`21.5 s` SSD (`83x`)** · **`73.6 s` HYPIC** | NIAH `2/2`, `32.8–35.0 tok/s` |
| `524K` NIAH en vivo (`524,194` tok, `2/2`) | **`23.1 tok/s`** (`130.7` prefill) | **`20.6 tok/s`** (`103.1` prefill) | Solo **`1.85 GiB`** de KV `TQ4`, `0 MB` swap |

> **Modalidades y Vision**: `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 GB+) y `OXIL-Q3-MTP` (`44.17 GiB`, 64 GB+) están optimizados para texto, código, razonamiento y herramientas. Para Vision ViT nativa de 30 bloques en Macs de 96 GB+, usa `oxil models pull mistral5-native` (`58.94 GiB`).

## Qwen4 35B, Motor Universal Metal 4 (`Glimmer 1.5`, `Qwen3-4B`) y Audio/Video

Medido en el mismo **M1 Max 64 GB (Direct Metal 4, `kv=tq4`, `0 MB` swap)**:

| Modelo / Pipeline (`v0.2.0`, M1 Max 64 GB) | Decode / Prefill | Memoria / Contexto | Calidad / Notas |
| :--- | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B`** (`4-bit` + `DFlash2`) | **`114.6–116.9 tok/s`** (`181` pico, **`189.6`** `B=8`) | `1M` en vivo (`41.4 GiB`) · `500K` SSD `3.3 s` | **`4/4 QUALITY VERIFIED`** · `128K` `68.2 tok/s` · `0.19 s` Esc |
| **`Meta Muse Glimmer 1.5 30B`** + `DFlash2` (Universal Metal 4) | **`31.6–36.7 tok/s`** (**`49.3`** `B=8`, `42.1` tools) | `13.6 GiB` RAM · `26K`/`110K` NIAH `2/2` | **`4/4 QUALITY VERIFIED`** · `99.7%` `HotFork` · cero `libmlx` |
| **`Qwen3-4B-4bit`** (Universal Metal 4, `< 24 GB`) | **`70.6–73.4 tok/s`** (**`235.6`** `B=8`) · `313` prefill | `2.78 GiB` RAM · `2.07 s` carga · `106 ms` TTFT | **`4/4 QUALITY VERIFIED`** · `211 ms` Turn-2 · cero `libmlx` |
| **`Cohere Transcribe 2.0 Nano`** (ASR nativo Metal 4) | **`0.48–1.42 s`** latencia | **`0 MiB` en reposo** (`912 MB` lazy) | **`0.00% WER`** (FLEURS EN/FR) · `video_url` e `input_audio` E2E |

## Matriz recomendada según RAM del Mac (`oxil doctor` / `oxil setup`)

| RAM del Mac | Preset Qwen4 / Universal recomendado | Preset Mistral 5 95B recomendado | Estrategia de memoria |
| :--- | :--- | :--- | :--- |
| **`8–18 GB`** | `oxil models pull qwen3-4b` (`2.8 GiB`) | — | Direct Metal 4 puro (sin `libmlx`, `71–73 tok/s`) |
| **`24 GB`** | `qwen4-oq2.5e` (`14.5 GiB`) o `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` auto (`64K–128K`, `0 MB` swap) |
| **`32–36 GB`** | `swift-qwen4` (`21.3 GiB`) o `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` auto (`128K–1M`) |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | **`oxil models pull mistral5-q2.5`** (`34.94 GiB`) | FITQ+LDLQ `128K–524K` sin swap |
| **`64 GB`** | `oxil models pull swift-qwen4` (`32.1 GiB`) | `mistral5-q2.5` (`34.9 GiB`) o `mistral5-q3` (`44.2 GiB`) | Qwen4 `1M` / Mistral 5 `524K` sin swap |
| **`96–512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` (`58.94 GiB`) | Todo en RAM + ViT 30 bloques |

## Agentes de código, Cuantizador GPU y Ranking Mac

- **14+ agentes de código y apps en 1 comando** (Anthropic `/v1/messages` nativo + OpenAI `/v1/chat/completions`, esfuerzo `off / low / medium / high / xhigh / max`): **Claude Code** (`oxil launch claude`) · **GitHub Copilot CLI** (`oxil launch copilot`) · **OpenCode** (`oxil code .`) · **Aider** · **Cline** · **Kilo Code** · **OpenClaw** · **Hermes** · **OpenHands** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo / Continue** (`oxil launch editor`).
- **Evaluación verificada y ranking Mac**: `oxil bench --eval --share` ejecuta 4 pruebas deterministas y publica de forma opcional un resultado firmado SHA-256 en [oxil.dev/leaderboard](https://oxil.dev/leaderboard) (sin rutas locales ni PII).
- **Cuantizador local Metal 4**: `oxil quantize <in> <out> --preset 48gb` (o `m5-q3-mixed`, compatible con `--dry-run`).

---

- **Documentación completa y scripts de reproducción**: [README.md (English)](../README.md) · [Notas técnicas Direct Metal 3/4](DIRECT_METAL_ENGINE.md)
- **Sitio oficial y licencia**: [https://oxil.dev](https://oxil.dev) · [Ranking Mac](https://oxil.dev/leaderboard) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
