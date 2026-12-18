[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | **Português**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Motor de inferência local LLM e VLM de baixo nível para Apple Silicon" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.1.9: motor de inferência local em Rust + Direct Metal 4 para Apple Silicon (M1 a M6).</strong><br />
  Zero Python · Binário nativo único · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="../README.md">README completo em inglês</a>
</p>

---

## Por que OXIL

Rodar agentes de código locais com contexto muito longo (`Claude Code`, `OpenCode`, `Aider`, `Cline`) em um Mac de 24 GB a 512 GB costuma esbarrar em três paredes: caches KV sem quantização estouram a memória e ativam swap no macOS, editar um arquivo no meio do projeto ou reiniciar o servidor obriga a recalcular centenas de milhares de tokens, e grafos genéricos desperdiçam largura de banda do Metal.

O OXIL resolve esses três gargalos nativamente em Rust com kernels Direct Metal 4 escritos à mão: filas Metal 4 e conjuntos de residência ativos por padrão de M1 a M6, cache KV `TQ4` de 4 bits que mantém 524K–1M tokens em 64 GB sem swap, `HotSessionPool`, emenda no meio do contexto (`HYPIC`) e retomada a frio em `NVMe SSD`.

## Início rápido em 3 comandos

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q3   # ou para Qwen4: oxil models pull swift-qwen4
oxil launch claude             # também: oxil code .  |  oxil bench --long
```

> `oxil models pull` ativa o modelo automaticamente após o download (e baixa o rascunho `DFlash2` junto com Qwen4). `oxil launch` e `oxil code` iniciam o `oxil-server` em segundo plano e configuram o agente automaticamente.

## Mistral 5 Nano (95B-A7B, Direct Metal 4 puro) — resultados medidos

Medido ao vivo em um **Apple M1 Max 64 GB (2021, macOS 27, zero `libmlx`, cabeça `MTP depth=3` integrada, `kv=tq4`)** com [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP) (`44.17 GiB`):

| Teste (M1 Max 64 GB, Direct Metal 4 puro) | Resultado | Referência / Memória |
| :--- | :---: | :--- |
| Decodificação `B=1` (`thinking=off`) | **`61.1 tok/s`** | TTFT `310 ms`, `0` tokens extras de pensamento |
| Decodificação `B=1` (`thinking=on`, `MTP depth=3`) | **`42.2 - 52.3 tok/s`** | Decodificação especulativa `MTP` sem perda |
| Continuous batching `B=8` (multiagente) | **`83.7 tok/s`** | `0 MB` swap (`B=4`: `78.8 tok/s`) |
| Carregamento a frio (`mmap` zero-copy) | **`1.24 s`** | **`14x`** mais rápido que Python MLX |
| Prefill a frio `16K` (`T=512` MMA agrupado) | **`223.3 tok/s`** | **`7.9x`** mais rápido que Python MLX |
| Contexto `128K` (`131,211` tok, NIAH `2/2`) | **`43.0 tok/s`** | Turno 2 `HotSession` **`596 ms`**, `860 MiB` KV, `0 MB` swap |
| Reinício a frio SSD NVMe `268K` (`M5S1`) | **`21.5 s` TTFT** | **`83x`** vs. frio, `32.8 tok/s`, NIAH `2/2` |
| Edição no meio do contexto `268K` (`HYPIC-M5`) | **`73.6 s` TTFT** | **`24.4x`** vs. frio, `221,760` tok emendados GPU, `35.0 tok/s` |
| `524K` NIAH ao vivo (`524,194` tok, `2/2`) | **`20.6 tok/s`** | Apenas **`1.85 GiB`** de KV `TQ4`, `0 MB` swap |
| Paridade numérica vs. `MXFP4` nativo | **`KL = 3.22e-7`** | `top-1` idêntico |

> **Nota sobre modalidades e Vision**: `OXIL-Q3-MTP` (`44.17 GiB`, para Macs de 64 GB) é dedicado a texto, código, raciocínio (`[THINK]`) e chamadas de ferramentas (`[TOOL_CALLS]`), omitindo os `3.11 GiB` do Vision ViT de 30 blocos para liberar memória para contextos longos. Para Vision nativa em Macs de 96 GB+, use `oxil models pull mistral5-native` (`58.94 GiB` oficial `MXFP4+FP8+ViT`). Pacotes `FITQ` 2-bit / 2.5-bit para Macs de 36–48 GB chegam em breve em [huggingface.co/oxil-engine](https://huggingface.co/oxil-engine).

## Qwen4 35B-A3B (Direct Metal 4 padrão em M1–M6) — resultados medidos

Medido no mesmo **M1 Max 64 GB (`Swift-Qwen4-35B-A3B-MLX-4bit` + `DFlash2` + `TQ4`)**:

| Teste (M1 Max 64 GB, Direct Metal 4) | Resultado | Notas |
| :--- | :---: | :--- |
| Decodificação de código greedy (`oxil bench`) | **`111.3 tok/s`** | **`+45 %`** frente à `v0.1.7` |
| Pico solo do motor | **`181.0 tok/s`** | Direct Metal 4 `L<=16` especulativo sem perda |
| Continuous batching `B=8` agregado | **`187.5 tok/s`** | `33.3 GiB` RAM, `0 MB` swap |
| Kernels Apple10 M5 NAX unificados | **`22` kernels NAX** | Cobertura completa afim `4 / 6 / 8-bit` |
| Retomada a frio SSD NVMe `500K` | **`3.3 s`** | **`307x`** mais rápido que a frio |
| Retomada a frio SSD NVMe `~1M` (`986.4K`) | **`24.1 s`** | **`84x`** mais rápido, `43.2 GB` RAM ao vivo |
| Cancelamento `Esc` + rewind em `987K` | **`0.19 s`** | Zero cópia KV, recall `2/2` exato |

## Matriz recomendada por RAM do Mac

Execute `oxil doctor` ou `oxil setup` para detectar seu chip e memória unificada automaticamente:

| RAM do Mac | Preset Qwen4 35B recomendado | Preset Mistral 5 95B recomendado | Estratégia de memória |
| :--- | :--- | :--- | :--- |
| **`24 GB`** | `oxil models pull qwen4-oq2.5e` | *(arquiteturas menores em breve)* | `PLE mmap` auto (`~14.5 GiB` boot, `64K-128K`) |
| **`32-36 GB`** | `swift-qwen4` / `qwen4-oq3e` | *`FITQ t2` em breve* | `PLE mmap` auto (`17.3-21.3 GiB`, `128K-1M`) |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | *`FITQ t2.5` em breve* | `PLE mmap` (`21.3-30 GiB`, `500K-1M`) |
| **`64 GB`** | `oxil models pull swift-qwen4` | `oxil models pull mistral5-q3` | Qwen4 `32.1 GiB` RAM / Mistral 5 `44.17 GiB` sem swap |
| **`96-512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` | Tudo em RAM, Mistral 5 com ViT 30 blocos (`58.94 GiB`) |

## 14 agentes de código e apps compatíveis em 1 comando

O OXIL expõe nativamente **Anthropic `/v1/messages`** (`count_tokens`, `thinking`, `tool_use`) e **OpenAI `/v1/chat/completions`**, com controle completo de esforço de raciocínio `off / low / medium / high / xhigh / max`:

- **Agentes CLI**: **Claude Code** (`oxil launch claude`) · **OpenCode** (`oxil code .`) · **Aider** (`oxil launch aider`) · **Cline** (`oxil launch cline`) · **Kilo Code** (`oxil launch kilo`) · **OpenClaw** (`oxil launch openclaw`) · **Hermes Agent** (`oxil launch hermes`) · **OpenHands** (`oxil launch openhands`)
- **Apps desktop, Web UIs e editores**: **OpenCode Desktop** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo Code / Continue** (`oxil launch editor`)

---

- **Documentação completa e scripts de reprodução**: [README.md (English)](../README.md) · [Notas técnicas Direct Metal 3/4](DIRECT_METAL_ENGINE.md)
- **Site oficial e licença**: [https://oxil.dev](https://oxil.dev) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
