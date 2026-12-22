[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | **Português**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Motor de inferência local LLM e VLM de baixo nível para Apple Silicon" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.2.0: motor de inferência local em Rust + Direct Metal 4 para Apple Silicon (M1 a M6).</strong><br />
  Rust puro · Binário nativo único · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="https://oxil.dev/leaderboard">Ranking Mac</a> · <a href="../README.md">README completo em inglês</a>
</p>

---

## Por que OXIL (`v0.2.0`)

Rodar agentes de código locais com contexto muito longo (`Claude Code`, `OpenCode`, `Aider`, `Cline`) em um Mac de 8 GB a 512 GB costuma esbarrar em três paredes: caches KV sem quantização ativam swap no macOS, editar um arquivo no meio do projeto ou reiniciar o servidor obriga a recalcular centenas de milhares de tokens, e grafos genéricos desperdiçam largura de banda do Metal.

O OXIL resolve esses três gargalos em **Rust puro + kernels Direct Metal 4 escritos à mão**: **Mistral 5 Nano 95B a partir de 48 GB de RAM** (`OXIL-Q2.5-FITQ-MTP`, `34.94 GiB`, `0 MB` swap), novo **motor universal Direct Metal 4** (**Meta Muse Glimmer 1.5 30B + DFlash2** e **Qwen3-4B**, sem `libmlx`), **análise nativa Metal 4 de áudio e vídeo-com-áudio** (**Cohere Transcribe 2.0 Nano**, `912 MB`, `0.00% WER` EN/FR), **`oxil bench --eval --share`** (`oxil.dev/leaderboard`) e o quantizador GPU **`oxil quantize`**.

## Início rápido em 3 comandos

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q2.5   # 48 GB+ (ou mistral5-q3, swift-qwen4, glimmer-1.5, qwen3-4b)
oxil launch claude               # também: oxil code .  |  oxil bench --eval --share  |  oxil bench --long
```

> `oxil models pull` ativa o modelo automaticamente após o download (e inclui o rascunho `DFlash2` para Qwen4 e Glimmer 1.5). `oxil launch` e `oxil code` iniciam o `oxil-server` em segundo plano e configuram o agente automaticamente.

## Mistral 5 Nano (95B-A7B, Direct Metal 4 puro) — resultados medidos

Medido ao vivo em um **Apple M1 Max 64 GB (2021, macOS 27, zero `libmlx`, cabeça `MTP depth=3` integrada, `kv=tq4`)**:

| Teste (M1 Max 64 GB, Direct Metal 4 puro) | `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 GB+) | `OXIL-Q3-MTP` (`44.17 GiB`, 64 GB+) | Referência / Memória |
| :--- | :---: | :---: | :--- |
| Verificação de qualidade `--eval` (código/mat/tools/NIAH) | **`4/4 QUALITY VERIFIED`** | **`4/4 QUALITY VERIFIED`** | `0 MB` swap · prova SHA-256 |
| PPL 4K e KL FP32 vs `MXFP4` nativo (`63.33 GiB`) | **`5.165` · `0.0704` KL** | `5.247` · `0.0844` KL | FITQ+LDLQ supera Q3 afim com **`-9.23 GiB`** RAM |
| Paridade oficial `effort=max` (`MMLU-Pro`/`AIME25`/`GPQA-D`) | **`85.0%` / `83.3%` / `72.0%`** | — | Concluídas: `88.5%` / `100%` / `92.3%` (ref: `83%`/`88%`/`81%`) |
| Decodificação de código (`oxil bench`, greedy / `temp=0.6`) | **`54.0` / `57.2 tok/s`** | **`50.4` / `50.4 tok/s`** (`61.1` off) | `Q2.5-FITQ` é **`+13.5%`** mais rápido em sampled |
| Continuous batching `B=4` / `B=8` (multiagente) | **`81.3` / `83.9 tok/s`** | **`78.8` / `83.7 tok/s`** | `0 MB` swap (`SWARM B=3`: `69.8–70.3 tok/s`) |
| Carregamento a frio / Prefill `16K` | `2.2 s` · **`205–222.8 tok/s`** | **`1.24 s`** (`14x`) · **`223.3 tok/s`** | `7.9x` mais rápido que Python MLX |
| Contexto `128K` (NIAH `2/2`, `oxil bench --long`) | **`45.4–53.3 tok/s`** · **`349 ms`** T2 | **`53.2 tok/s`** (`+24%`) · **`348 ms`** T2 | Latência Turno 2 **`-41.6%`**, `0 MB` swap |
| `268K` NVMe SSD (`M5S1`) & Mid-Edit (`HYPIC-M5`) | `34.9 ms` `M5S1` · `1.83x` `HYPIC` | **`21.5 s` SSD (`83x`)** · **`73.6 s` HYPIC** | NIAH `2/2`, `32.8–35.0 tok/s` |
| `524K` NIAH ao vivo (`524,194` tok, `2/2`) | **`23.1 tok/s`** (`130.7` prefill) | **`20.6 tok/s`** (`103.1` prefill) | Apenas **`1.85 GiB`** de KV `TQ4`, `0 MB` swap |

> **Modalidades e Vision**: `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 GB+) e `OXIL-Q3-MTP` (`44.17 GiB`, 64 GB+) são dedicados a texto, código, raciocínio e ferramentas. Para Vision ViT nativa de 30 blocos em Macs de 96 GB+, use `oxil models pull mistral5-native` (`58.94 GiB`).

## Qwen4 35B, Motor Universal Metal 4 (`Glimmer 1.5`, `Qwen3-4B`) & Áudio/Vídeo

Medido no mesmo **M1 Max 64 GB (Direct Metal 4, `kv=tq4`, `0 MB` swap)**:

| Modelo / Pipeline (`v0.2.0`, M1 Max 64 GB) | Decode / Prefill | Memória / Contexto | Qualidade / Notas |
| :--- | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B`** (`4-bit` + `DFlash2`) | **`114.6–116.9 tok/s`** (`181` pico, **`189.6`** `B=8`) | `1M` ao vivo (`41.4 GiB`) · `500K` SSD `3.3 s` | **`4/4 QUALITY VERIFIED`** · `128K` `68.2 tok/s` · `0.19 s` Esc |
| **`Meta Muse Glimmer 1.5 30B`** + `DFlash2` (Universal Metal 4) | **`31.6–36.7 tok/s`** (**`49.3`** `B=8`, `42.1` tools) | `13.6 GiB` RAM · `26K`/`110K` NIAH `2/2` | **`4/4 QUALITY VERIFIED`** · `99.7%` `HotFork` · zero `libmlx` |
| **`Qwen3-4B-4bit`** (Universal Metal 4, `< 24 GB`) | **`70.6–73.4 tok/s`** (**`235.6`** `B=8`) · `313` prefill | `2.78 GiB` RAM · `2.07 s` load · `106 ms` TTFT | **`4/4 QUALITY VERIFIED`** · `211 ms` Turn-2 · zero `libmlx` |
| **`Cohere Transcribe 2.0 Nano`** (ASR nativo Metal 4) | **`0.48–1.42 s`** latência | **`0 MiB` em repouso** (`912 MB` lazy) | **`0.00% WER`** (FLEURS EN/FR) · `video_url` e `input_audio` E2E |

## Matriz recomendada por RAM do Mac (`oxil doctor` / `oxil setup`)

| RAM do Mac | Preset Qwen4 / Universal recomendado | Preset Mistral 5 95B recomendado | Estratégia de memória |
| :--- | :--- | :--- | :--- |
| **`8–18 GB`** | `oxil models pull qwen3-4b` (`2.8 GiB`) | — | Direct Metal 4 puro (sem `libmlx`, `71–73 tok/s`) |
| **`24 GB`** | `qwen4-oq2.5e` (`14.5 GiB`) ou `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` auto (`64K–128K`, `0 MB` swap) |
| **`32–36 GB`** | `swift-qwen4` (`21.3 GiB`) ou `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` auto (`128K–1M`) |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | **`oxil models pull mistral5-q2.5`** (`34.94 GiB`) | FITQ+LDLQ `128K–524K` sem swap |
| **`64 GB`** | `oxil models pull swift-qwen4` (`32.1 GiB`) | `mistral5-q2.5` (`34.9 GiB`) ou `mistral5-q3` (`44.2 GiB`) | Qwen4 `1M` / Mistral 5 `524K` sem swap |
| **`96–512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` (`58.94 GiB`) | Tudo em RAM + ViT 30 blocos |

## Agentes de código, Quantizador GPU & Ranking Mac

- **14+ agentes de código e apps em 1 comando** (Anthropic `/v1/messages` nativo + OpenAI `/v1/chat/completions`, esforço `off / low / medium / high / xhigh / max`): **Claude Code** (`oxil launch claude`) · **GitHub Copilot CLI** (`oxil launch copilot`) · **OpenCode** (`oxil code .`) · **Aider** · **Cline** · **Kilo Code** · **OpenClaw** · **Hermes** · **OpenHands** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo / Continue** (`oxil launch editor`).
- **Avaliação verificada e ranking Mac**: `oxil bench --eval --share` executa 4 testes determinísticos e publica opcionalmente um resultado assinado SHA-256 em [oxil.dev/leaderboard](https://oxil.dev/leaderboard) (sem caminhos locais ou PII).
- **Quantizador local Metal 4**: `oxil quantize <in> <out> --preset 48gb` (ou `m5-q3-mixed`, suporte a `--dry-run`).

---

- **Documentação completa e scripts de reprodução**: [README.md (English)](../README.md) · [Notas técnicas Direct Metal 3/4](DIRECT_METAL_ENGINE.md)
- **Site oficial e licença**: [https://oxil.dev](https://oxil.dev) · [Ranking Mac](https://oxil.dev/leaderboard) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
