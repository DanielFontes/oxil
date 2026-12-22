[English](../README.md) | **简体中文** | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - 面向 Apple Silicon 的底层本地 LLM 与 VLM 推理引擎" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.2.0：专为 Apple Silicon（M1 至 M6）打造的 Rust + Direct Metal 4 本地大语言模型与多模态推理引擎。</strong><br />
  纯 Rust · 原生单二进制 · Apache-2.0 开源 · <a href="https://oxil.dev">oxil.dev</a> · <a href="https://oxil.dev/leaderboard">Mac 排行榜</a> · <a href="../README.md">完整英文文档</a>
</p>

---

## 为什么选择 OXIL（`v0.2.0`）

在 8 GB 至 512 GB 统一内存的 Mac 上运行超长上下文编程智能体（`Claude Code`、`OpenCode`、`Aider`、`Cline` 等）通常会撞上三堵墙：未量化 KV 缓存触发 macOS 交换内存、修改中间文件或重启服务后被迫重新计算数十万 Token、以及通用计算图难以榨干 Metal 硬件带宽。

OXIL 用 **纯 Rust + 手写 Direct Metal 4 内核** 彻底打破这些瓶颈：**48 GB Mac 原生运行 Mistral 5 Nano 95B**（`OXIL-Q2.5-FITQ-MTP`，`34.94 GiB`，`0 MB` swap）、全新 **通用 Direct Metal 4 引擎**（**Meta Muse Glimmer 1.5 30B + DFlash2** 与 **Qwen3-4B**，零 `libmlx` 依赖）、**Metal 4 原生音频与视频音频分析**（**Cohere Transcribe 2.0 Nano**，`912 MB`，EN/FR `0.00% WER`）、可验证的 **`oxil bench --eval --share`**（`oxil.dev/leaderboard`）以及 GPU 量化命令行 **`oxil quantize`**。

## 3 条命令快速开始

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q2.5   # 48 GB+（也支持 mistral5-q3、swift-qwen4、glimmer-1.5、qwen3-4b）
oxil launch claude               # 或: oxil code .  |  oxil bench --eval --share  |  oxil bench --long
```

> `oxil models pull` 会自动激活对应权重（拉取 Qwen4 与 Glimmer 1.5 时自动附带 `DFlash2` 草稿模型）；`oxil launch` 与 `oxil code` 会自动启动后台 `oxil-server` 并完成代理配置。

## Mistral 5 Nano（95B-A7B，纯 Direct Metal 4）实测表现

在 **2021 款 Apple M1 Max 64 GB（macOS 27，零 `libmlx`，内置 `MTP depth=3`，`kv=tq4`）** 上实测：

| 测试项目（M1 Max 64 GB，纯 Direct Metal 4） | `OXIL-Q2.5-FITQ-MTP`（`34.94 GiB`，48 GB+） | `OXIL-Q3-MTP`（`44.17 GiB`，64 GB+） | 对比 / 显存占用 |
| :--- | :---: | :---: | :--- |
| 确定性质量校验 `--eval`（代码/数学/工具/NIAH） | **`4/4 QUALITY VERIFIED`** | **`4/4 QUALITY VERIFIED`** | `0 MB` swap · SHA-256 校验 |
| 4K 留出集 PPL & FP32 KL（对比原生 `63.33 GiB`） | **`5.165` · `0.0704` KL** | `5.247` · `0.0844` KL | FITQ+LDLQ 省 **`9.23 GiB`** 且精度更高 |
| 官方 `effort=max` 推理基准（`MMLU-Pro`/`AIME25`/`GPQA-D`） | **`85.0%` / `83.3%` / `72.0%`** | — | 完成项：`88.5%` / `100%` / `92.3%`（官方参考 `83%`/`88%`/`81%`） |
| 代码生成解码（`oxil bench`，greedy / `temp=0.6`） | **`54.0` / `57.2 tok/s`** | **`50.4` / `50.4 tok/s`**（`61.1` off） | `Q2.5-FITQ` 采样速度反超 Q3 **`+13.5%`** |
| 连续批处理 `B=4` / `B=8`（多智能体并发） | **`81.3` / `83.9 tok/s`** | **`78.8` / `83.7 tok/s`** | `0 MB` swap（`SWARM B=3`: `69.8–70.3 tok/s`） |
| 冷加载 / `16K` 冷预填充 | `2.2 s` · **`205–222.8 tok/s`** | **`1.24 s`**（`14x`）· **`223.3 tok/s`** | 较 Python MLX 快 `7.9x` |
| `128K` 长上下文（NIAH `2/2`，`oxil bench --long`） | **`45.4–53.3 tok/s`** · **`349 ms`** T2 | **`53.2 tok/s`**（`+24%`）· **`348 ms`** T2 | Turn-2 延迟降低 **`-41.6%`**，`0 MB` swap |
| `268K` NVMe SSD（`M5S1`）& 中间编辑（`HYPIC-M5`） | `34.9 ms` `M5S1` · `1.83x` `HYPIC` | **`21.5 s` SSD（`83x`）** · **`73.6 s` HYPIC** | `2/2` 精确召回，`32.8–35.0 tok/s` |
| `524K` 实时大海捞针（`524,194` tok，NIAH `2/2`） | **`23.1 tok/s`**（`130.7` prefill） | **`20.6 tok/s`**（`103.1` prefill） | 仅占 **`1.85 GiB`** `TQ4` KV，`0 MB` swap |

> **版本与视觉说明**：`OXIL-Q2.5-FITQ-MTP`（`34.94 GiB`，48 GB+ Mac）和 `OXIL-Q3-MTP`（`44.17 GiB`，64 GB+ Mac）专注于文本、编程、推理（`[THINK]`）与工具调用（`[TOOL_CALLS]`）。如需原生 30 层视觉 ViT，96 GB 及以上 Mac 可使用 `oxil models pull mistral5-native`（`58.94 GiB`）。

## Qwen4 35B、通用 Metal 4 引擎（`Glimmer 1.5`、`Qwen3-4B`）与原生音视频

在同款 **M1 Max 64 GB（Direct Metal 4，`kv=tq4`，`0 MB` swap）** 上实测：

| 模型 / 引擎（`v0.2.0`，M1 Max 64 GB） | 解码 / 预填充速度 | 内存 / 上下文 | 质量校验与说明 |
| :--- | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B`**（`4-bit` + `DFlash2`） | **`114.6–116.9 tok/s`**（`181` 峰值，**`189.6`** `B=8`） | `1M` 实时（`41.4 GiB`）· `500K` SSD `3.3 s` | **`4/4 QUALITY VERIFIED`** · `128K` `68.2 tok/s` · `0.19 s` Esc |
| **`Meta Muse Glimmer 1.5 30B`** + `DFlash2`（通用 Metal 4） | **`31.6–36.7 tok/s`**（**`49.3`** `B=8`，`42.1` 工具） | `13.6 GiB` RAM · `26K`/`110K` NIAH `2/2` | **`4/4 QUALITY VERIFIED`** · `99.7%` `HotFork` · 零 `libmlx` |
| **`Qwen3-4B-4bit`**（通用 Metal 4，`< 24 GB` Mac） | **`70.6–73.4 tok/s`**（**`235.6`** `B=8`）· `313` prefill | `2.78 GiB` RAM · `2.07 s` 加载 · `106 ms` TTFT | **`4/4 QUALITY VERIFIED`** · `211 ms` Turn-2 · 零 `libmlx` |
| **`Cohere Transcribe 2.0 Nano`**（原生 Metal 4 ASR） | **`0.48–1.42 s`** 延迟 | **空闲 `0 MiB`**（`912 MB` 按需加载） | **`0.00% WER`**（FLEURS EN/FR）· 端到端 `video_url` 与 `input_audio` |

## 按 Mac 内存容量推荐配置（`oxil doctor` / `oxil setup`）

| Mac 统一内存 | 推荐 Qwen4 / 通用引擎预设 | 推荐 Mistral 5 95B 预设 | 内存策略与说明 |
| :--- | :--- | :--- | :--- |
| **`8–18 GB`** | `oxil models pull qwen3-4b`（`2.8 GiB`） | — | 纯 Direct Metal 4（零 `libmlx`，`71–73 tok/s`） |
| **`24 GB`** | `qwen4-oq2.5e`（`14.5 GiB`）或 `glimmer-1.5`（`13.6 GiB`） | — | `PLE mmap` 自动启用（`64K–128K`，零 swap） |
| **`32–36 GB`** | `swift-qwen4`（`21.3 GiB`）或 `glimmer-1.5`（`13.6 GiB`） | — | `PLE mmap` 自动启用（`128K–1M`） |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | **`oxil models pull mistral5-q2.5`**（`34.94 GiB`） | FITQ+LDLQ `128K–524K` 零 swap |
| **`64 GB`** | `oxil models pull swift-qwen4`（`32.1 GiB`） | `mistral5-q2.5`（`34.9 GiB`）或 `mistral5-q3`（`44.2 GiB`） | Qwen4 `1M` / Mistral 5 `524K` 零 swap |
| **`96–512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native`（`58.94 GiB`） | 全精度常驻内存 + 30 层视觉 ViT |

## 智能体生态、GPU 量化器与 Mac 排行榜

- **一键接入 14+ 款主流编程智能体与桌面应用**（原生 Anthropic `/v1/messages` + OpenAI `/v1/chat/completions`，支持 `off / low / medium / high / xhigh / max` 推理强度）：**Claude Code** (`oxil launch claude`) · **GitHub Copilot CLI** (`oxil launch copilot`) · **OpenCode** (`oxil code .`) · **Aider** · **Cline** · **Kilo Code** · **OpenClaw** · **Hermes** · **OpenHands** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo / Continue** (`oxil launch editor`)。
- **确定性评估与分享排行榜**：运行 `oxil bench --eval --share` 完成 4 项质量校验并自愿提交带 SHA-256 防篡改摘要的成绩至 [oxil.dev/leaderboard](https://oxil.dev/leaderboard)（无本地路径或隐私泄露）。
- **本地 Metal 4 GPU 量化器**：`oxil quantize <in> <out> --preset 48gb`（或 `m5-q3-mixed`，支持 `--dry-run`）。

---

- **完整文档、架构图与复现脚本**：[README.md (English)](../README.md) · [Direct Metal 3/4 引擎技术深度解析](DIRECT_METAL_ENGINE.md)
- **官方网站与开源协议**：[https://oxil.dev](https://oxil.dev) · [Mac 排行榜](https://oxil.dev/leaderboard) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
