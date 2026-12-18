[English](../README.md) | **简体中文** | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - 面向 Apple Silicon 的底层本地 LLM 与 VLM 推理引擎" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.1.9：专为 Apple Silicon（M1 至 M6）打造的 Rust + Direct Metal 4 本地大语言模型与多模态推理引擎。</strong><br />
  零 Python 依赖 · 原生单二进制 · Apache-2.0 开源 · <a href="https://oxil.dev">oxil.dev</a> · <a href="../README.md">完整英文文档</a>
</p>

---

## 为什么选择 OXIL

在 24 GB 至 512 GB 统一内存的 Mac 上运行超长上下文编程智能体（`Claude Code`、`OpenCode`、`Aider`、`Cline` 等）通常会撞上三堵墙：未量化 KV 缓存触发 macOS 交换内存、修改中间文件或重启服务后被迫重新计算数十万 Token、以及通用计算图难以榨干 Metal 硬件带宽。

OXIL 用 Rust + 手写 Direct Metal 4 内核原生解决这三大瓶颈：全系列 M1 至 M6 默认启用 Metal 4 命令队列与常驻内存集，`TQ4` 4-bit KV 缓存把 524K–1M 实时上下文压进 64 GB 内存且零交换，配合 `HotSessionPool`、`HYPIC` 中间编辑拼接与 `NVMe SSD` 冷启动恢复，让本地代码智能体真正做到低延迟、高吞吐。

## 3 条命令快速开始

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q3   # 或 Qwen4: oxil models pull swift-qwen4
oxil launch claude             # 也支持: oxil code .  |  oxil bench --long
```

> `oxil models pull` 会自动激活对应权重（拉取 Qwen4 时自动附带 `DFlash2` 草稿模型）；`oxil launch` 与 `oxil code` 会自动启动后台 `oxil-server` 并完成代理配置。

## Mistral 5 Nano（95B-A7B，纯 Direct Metal 4）实测表现

在 **2021 款 Apple M1 Max 64 GB（macOS 27，零 `libmlx` 依赖，内置 `MTP depth=3`，`kv=tq4`）** 上运行 [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP)（`44.17 GiB`）：

| 测试项目（M1 Max 64 GB，纯 Direct Metal 4） | 实测成绩 | 对比 / 显存占用 |
| :--- | :---: | :--- |
| 单流解码 `B=1`（`thinking=off`） | **`61.1 tok/s`** | `310 ms` TTFT，零多余思考 Token |
| 单流解码 `B=1`（`thinking=on`，`MTP depth=3`） | **`42.2 - 52.3 tok/s`** | 内置 `MTP` 无损推测解码 |
| 连续批处理 `B=8`（多智能体并发） | **`83.7 tok/s`** | `0 MB` swap（`B=4`: `78.8 tok/s`） |
| 冷加载时间（`mmap` 零拷贝） | **`1.24 s`** | 相比 Python MLX 快 **`14x`** |
| `16K` 冷预填充（`T=512` 分组 MMA） | **`223.3 tok/s`** | 相比 Python MLX 快 **`7.9x`** |
| `128K` 长上下文（`131,211` tok，NIAH `2/2`） | **`43.0 tok/s`** | Turn-2 热会话 **`596 ms`**，`860 MiB` KV，`0 MB` swap |
| `268K` NVMe SSD 冷重启恢复（`M5S1`） | **`21.5 s` TTFT** | 相比冷预填充快 **`83x`**，`32.8 tok/s`，NIAH `2/2` |
| `268K` 中间代码编辑拼接（`HYPIC-M5`） | **`73.6 s` TTFT** | 相比冷预填充快 **`24.4x`**，`221,760` tok GPU 拼接，`35.0 tok/s` |
| `524K` 实时大海捞针（`524,194` tok，NIAH `2/2`） | **`20.6 tok/s`** | 仅占 **`1.85 GiB`** `TQ4` KV，`0 MB` swap |
| 相对原生 `MXFP4` 精度偏差 | **`KL = 3.22e-7`** | `top-1` 精确一致 |

> **版本与视觉能力说明**：`OXIL-Q3-MTP`（`44.17 GiB`，适合 64 GB Mac）专为文本、编程、深度推理（`[THINK]`）与工具调用（`[TOOL_CALLS]`）优化，刻意不含 `3.11 GiB` 的 30 层视觉 ViT 权重以留足超长上下文内存。如需原生 30 层视觉 ViT，96 GB 及以上 Mac 可使用 `oxil models pull mistral5-native`（官方 `58.94 GiB` `MXFP4+FP8+ViT`）。面向 36–48 GB Mac 的 2-bit / 2.5-bit `FITQ` 网格量化包即将发布至 [huggingface.co/oxil-engine](https://huggingface.co/oxil-engine)。

## Qwen4 35B-A3B（M1 至 M6 默认 Direct Metal 4）实测表现

在同款 **M1 Max 64 GB（`Swift-Qwen4-35B-A3B-MLX-4bit` + `DFlash2` + `TQ4`）** 上实测：

| 测试项目（M1 Max 64 GB，Direct Metal 4） | 实测成绩 | 说明 |
| :--- | :---: | :--- |
| 代码生成贪婪解码（`oxil bench`） | **`111.3 tok/s`** | 较 `v0.1.7` 提升 **`+45%`** |
| 单流峰值解码速度 | **`181.0 tok/s`** | Direct Metal 4 `L<=16` 无损推测解码 |
| 连续批处理 `B=8` 总吞吐 | **`187.5 tok/s`** | `33.3 GiB` 内存占用，`0 MB` swap |
| Apple10 M5 NAX 统一加速 | **`22` 个 NAX 内核** | 完整覆盖 `4 / 6 / 8-bit` 仿射量化 |
| `500K` NVMe SSD 冷重启恢复 | **`3.3 s`** | 较冷预填充快 **`307x`** |
| `~1M`（`986.4K`）NVMe SSD 冷重启恢复 | **`24.1 s`** | 较冷预填充快 **`84x`**，`43.2 GB` 内存实时运行 |
| `987K` 上下文 `Esc` 取消回滚 | **`0.19 s`** | 零 KV 拷贝检查点回退，`2/2` 精确召回 |

## 按 Mac 内存容量推荐配置

运行 `oxil doctor` 或 `oxil setup` 可自动检测芯片与统一内存并推荐最佳配置：

| Mac 统一内存 | 推荐 Qwen4 35B 预设 | 推荐 Mistral 5 95B 预设 | 内存策略与说明 |
| :--- | :--- | :--- | :--- |
| **`24 GB`** | `oxil models pull qwen4-oq2.5e` | *(敬请期待更小架构)* | `PLE mmap` 自动启用（`~14.5 GiB` 启动，`64K-128K`） |
| **`32-36 GB`** | `swift-qwen4` / `qwen4-oq3e` | *即将推出 `FITQ t2`* | `PLE mmap` 自动启用（`17.3-21.3 GiB`，`128K-1M`） |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | *即将推出 `FITQ t2.5`* | `PLE mmap`（`21.3-30 GiB`，`500K-1M`） |
| **`64 GB`** | `oxil models pull swift-qwen4` | `oxil models pull mistral5-q3` | Qwen4 `32.1 GiB` 全内存；Mistral 5 `44.17 GiB` 零 swap |
| **`96-512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` | 全精度常驻内存；Mistral 5 含 30 层视觉 ViT（`58.94 GiB`） |

## 一键接入 14 款主流 AI 编程智能体与客户端

OXIL 同时提供原生 **Anthropic `/v1/messages`**（含 `count_tokens`、`thinking` 与 `tool_use`）以及 **OpenAI `/v1/chat/completions`** 接口，且支持 `off / low / medium / high / xhigh / max` 多档推理强度控制：

- **命令行编程智能体**：**Claude Code** (`oxil launch claude`) · **OpenCode** (`oxil code .`) · **Aider** (`oxil launch aider`) · **Cline** (`oxil launch cline`) · **Kilo Code** (`oxil launch kilo`) · **OpenClaw** (`oxil launch openclaw`) · **Hermes Agent** (`oxil launch hermes`) · **OpenHands** (`oxil launch openhands`)
- **桌面应用、Web UI 与编辑器**：**OpenCode Desktop** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo Code / Continue** (`oxil launch editor`)

---

- **完整文档、架构图与复现脚本**：[README.md (English)](../README.md) · [Direct Metal 3/4 引擎技术深度解析](DIRECT_METAL_ENGINE.md)
- **官方网站与开源协议**：[https://oxil.dev](https://oxil.dev) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
