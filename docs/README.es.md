[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | **Español** | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Motor de inferencia local LLM y VLM de bajo nivel para Apple Silicon" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.1.9: motor de inferencia local en Rust + Direct Metal 4 para Apple Silicon (M1 a M6).</strong><br />
  Sin Python · Binario nativo autónomo · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="../README.md">README completo en inglés</a>
</p>

---

## Por qué OXIL

Ejecutar agentes de código locales de contexto largo (`Claude Code`, `OpenCode`, `Aider`, `Cline`) en un Mac de 24 GB a 512 GB suele chocar con tres barreras: las cachés KV sin cuantizar saturan la memoria y disparan el swap de macOS, editar un archivo en medio de la conversación o reiniciar el servidor obliga a recalcular cientos de miles de tokens, y los grafos genéricos desaprovechan el ancho de banda de Metal.

OXIL resuelve estos tres problemas de forma nativa en Rust + kernels Direct Metal 4 escritos a mano: colas Metal 4 y conjuntos de residencia activos por defecto en M1–M6, caché KV `TQ4` de 4 bits que permite correr 524K–1M tokens en 64 GB sin swap, `HotSessionPool`, empalme en medio del contexto (`HYPIC`) y reanudación en frío desde `NVMe SSD`.

## Inicio rápido en 3 comandos

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q3   # o para Qwen4: oxil models pull swift-qwen4
oxil launch claude             # también: oxil code .  |  oxil bench --long
```

> `oxil models pull` activa automáticamente el modelo descargado (e incluye el borrador `DFlash2` para Qwen4). `oxil launch` y `oxil code` arrancan `oxil-server` en segundo plano y configuran el agente automáticamente.

## Mistral 5 Nano (95B-A7B, Direct Metal 4 puro) — resultados medidos

Medido en vivo en un **Apple M1 Max 64 GB (2021, macOS 27, cero `libmlx`, cabezal `MTP depth=3` integrado, `kv=tq4`)** con [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP) (`44.17 GiB`):

| Prueba (M1 Max 64 GB, Direct Metal 4 puro) | Resultado | Referencia / Memoria |
| :--- | :---: | :--- |
| Decodificación `B=1` (`thinking=off`) | **`61.1 tok/s`** | TTFT `310 ms`, `0` tokens extra de razonamiento |
| Decodificación `B=1` (`thinking=on`, `MTP depth=3`) | **`42.2 - 52.3 tok/s`** | Decodificación especulativa `MTP` sin pérdida |
| Batching continuo `B=8` (multiagente) | **`83.7 tok/s`** | `0 MB` swap (`B=4`: `78.8 tok/s`) |
| Carga en frío (`mmap` zero-copy) | **`1.24 s`** | **`14x`** más rápido que Python MLX |
| Prefill en frío `16K` (`T=512` MMA agrupado) | **`223.3 tok/s`** | **`7.9x`** más rápido que Python MLX |
| Contexto `128K` (`131,211` tok, NIAH `2/2`) | **`43.0 tok/s`** | Turno 2 `HotSession` **`596 ms`**, `860 MiB` KV, `0 MB` swap |
| Reinicio en frío SSD NVMe `268K` (`M5S1`) | **`21.5 s` TTFT** | **`83x`** vs. frío, `32.8 tok/s`, NIAH `2/2` |
| Edición intermedia `268K` (`HYPIC-M5`) | **`73.6 s` TTFT** | **`24.4x`** vs. frío, `221,760` tok empalmados GPU, `35.0 tok/s` |
| `524K` NIAH en vivo (`524,194` tok, `2/2`) | **`20.6 tok/s`** | Solo **`1.85 GiB`** de KV `TQ4`, `0 MB` swap |
| Paridad numérica frente a `MXFP4` nativo | **`KL = 3.22e-7`** | `top-1` idéntico |

> **Nota sobre modalidades y Vision**: `OXIL-Q3-MTP` (`44.17 GiB`, para Macs de 64 GB) está enfocado en texto, código, razonamiento (`[THINK]`) y llamadas a herramientas (`[TOOL_CALLS]`), omitiendo los `3.11 GiB` del codificador Vision ViT de 30 bloques para maximizar la memoria disponible en contextos largos. Para Vision nativa en Macs de 96 GB+, usa `oxil models pull mistral5-native` (`58.94 GiB` oficial `MXFP4+FP8+ViT`). Próximamente llegarán paquetes `FITQ` 2-bit / 2.5-bit para Macs de 36–48 GB en [huggingface.co/oxil-engine](https://huggingface.co/oxil-engine).

## Qwen4 35B-A3B (Direct Metal 4 por defecto en M1–M6) — resultados medidos

Medido en el mismo **M1 Max 64 GB (`Swift-Qwen4-35B-A3B-MLX-4bit` + `DFlash2` + `TQ4`)**:

| Prueba (M1 Max 64 GB, Direct Metal 4) | Resultado | Notas |
| :--- | :---: | :--- |
| Decodificación de código greedy (`oxil bench`) | **`111.3 tok/s`** | **`+45 %`** frente a `v0.1.7` |
| Pico individual del motor | **`181.0 tok/s`** | Direct Metal 4 `L<=16` especulativo sin pérdida |
| Batching continuo `B=8` agregado | **`187.5 tok/s`** | `33.3 GiB` RAM, `0 MB` swap |
| Kernels Apple10 M5 NAX unificados | **`22` kernels NAX** | Cobertura completa afín `4 / 6 / 8-bit` |
| Reanudación en frío SSD NVMe `500K` | **`3.3 s`** | **`307x`** más rápido que en frío |
| Reanudación en frío SSD NVMe `~1M` (`986.4K`) | **`24.1 s`** | **`84x`** más rápido, `43.2 GB` RAM en vivo |
| Cancelación `Esc` y rebobinado a `987K` | **`0.19 s`** | Cero copia KV, precisión `2/2` |

## Matriz recomendada según RAM del Mac

Ejecuta `oxil doctor` u `oxil setup` para detectar tu chip y memoria unificada automáticamente:

| RAM del Mac | Preset Qwen4 35B recomendado | Preset Mistral 5 95B recomendado | Estrategia de memoria |
| :--- | :--- | :--- | :--- |
| **`24 GB`** | `oxil models pull qwen4-oq2.5e` | *(arquitecturas más ligeras próximamente)* | `PLE mmap` auto (`~14.5 GiB` inicio, `64K-128K`) |
| **`32-36 GB`** | `swift-qwen4` / `qwen4-oq3e` | *`FITQ t2` próximamente* | `PLE mmap` auto (`17.3-21.3 GiB`, `128K-1M`) |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | *`FITQ t2.5` próximamente* | `PLE mmap` (`21.3-30 GiB`, `500K-1M`) |
| **`64 GB`** | `oxil models pull swift-qwen4` | `oxil models pull mistral5-q3` | Qwen4 `32.1 GiB` RAM / Mistral 5 `44.17 GiB` sin swap |
| **`96-512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` | Todo en RAM, Mistral 5 con ViT 30 bloques (`58.94 GiB`) |

## 14 agentes de código y aplicaciones compatibles en 1 comando

OXIL ofrece de serie **Anthropic `/v1/messages`** (`count_tokens`, `thinking`, `tool_use`) y **OpenAI `/v1/chat/completions`**, con control completo del esfuerzo de razonamiento `off / low / medium / high / xhigh / max`:

- **Agentes CLI**: **Claude Code** (`oxil launch claude`) · **OpenCode** (`oxil code .`) · **Aider** (`oxil launch aider`) · **Cline** (`oxil launch cline`) · **Kilo Code** (`oxil launch kilo`) · **OpenClaw** (`oxil launch openclaw`) · **Hermes Agent** (`oxil launch hermes`) · **OpenHands** (`oxil launch openhands`)
- **Apps de escritorio, Web UIs y editores**: **OpenCode Desktop** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo Code / Continue** (`oxil launch editor`)

---

- **Documentación completa y scripts de reproducción**: [README.md (English)](../README.md) · [Notas técnicas Direct Metal 3/4](DIRECT_METAL_ENGINE.md)
- **Sitio oficial y licencia**: [https://oxil.dev](https://oxil.dev) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
