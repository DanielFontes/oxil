[English](../README.md) | [简体中文](README.zh-CN.md) | **繁體中文** | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - 專為 Apple Silicon 打造的底層本地 LLM 與 VLM 推論引擎" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.1.9：專為 Apple Silicon（M1 至 M6）打造的 Rust + Direct Metal 4 本地大語言模型與多模態推論引擎。</strong><br />
  零 Python 依賴 · 原生單一執行檔 · Apache-2.0 開源 · <a href="https://oxil.dev">oxil.dev</a> · <a href="../README.md">完整英文說明</a>
</p>

---

## 為什麼選擇 OXIL

在配備 24 GB 至 512 GB 統一記憶體的 Mac 上執行超長上下文程式碼代理（`Claude Code`、`OpenCode`、`Aider`、`Cline` 等），往往會遇到三個瓶頸：未量化 KV 快取撐爆記憶體並觸發 macOS 交換檔、修改專案中間檔案或重啟伺服器後被迫重新計算數十萬 Token，以及通用圖形排程無法充分發揮 Metal 頻寬。

OXIL 採用 Rust 與手寫 Direct Metal 4 著色器從底層解決這三道高牆：M1 至 M6 全系列預設啟用 Metal 4 佇列與常駐記憶體集，`TQ4` 4-bit KV 快取讓 524K–1M 即時上下文在 64 GB 記憶體內零交換執行，搭配 `HotSessionPool`、`HYPIC` 中段編輯拼接與 `NVMe SSD` 冷啟動還原，讓本機開發代理真正流暢可用。

## 3 個指令快速上手

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q3   # 或 Qwen4: oxil models pull swift-qwen4
oxil launch claude             # 也支援: oxil code .  |  oxil bench --long
```

> `oxil models pull` 會自動啟用下載完成的模型（拉取 Qwen4 時自動搭配 `DFlash2` 草稿模型）；`oxil launch` 與 `oxil code` 會自動啟動背景 `oxil-server` 並完成設定。

## Mistral 5 Nano（95B-A7B，純 Direct Metal 4）實測數據

於 **2021 年款 Apple M1 Max 64 GB（macOS 27，零 `libmlx` 依賴，內建 `MTP depth=3`，`kv=tq4`）** 實測 [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP)（`44.17 GiB`）：

| 測試項目（M1 Max 64 GB，純 Direct Metal 4） | 實測成績 | 備註 / 記憶體佔用 |
| :--- | :---: | :--- |
| 單串流解碼 `B=1`（`thinking=off`） | **`61.1 tok/s`** | `310 ms` TTFT，零多餘思考 Token |
| 單串流解碼 `B=1`（`thinking=on`，`MTP depth=3`） | **`42.2 - 52.3 tok/s`** | 內建 `MTP` 無損推測解碼 |
| 連續批次處理 `B=8`（多代理並行） | **`83.7 tok/s`** | `0 MB` swap（`B=4`: `78.8 tok/s`） |
| 冷載入時間（`mmap` 零拷貝） | **`1.24 s`** | 較 Python MLX 快 **`14x`** |
| `16K` 冷預填充（`T=512` 分組 MMA） | **`223.3 tok/s`** | 較 Python MLX 快 **`7.9x`** |
| `128K` 長上下文（`131,211` tok，NIAH `2/2`） | **`43.0 tok/s`** | Turn-2 熱工作階段 **`596 ms`**，`860 MiB` KV，`0 MB` swap |
| `268K` NVMe SSD 冷重啟還原（`M5S1`） | **`21.5 s` TTFT** | 較冷預填充快 **`83x`**，`32.8 tok/s`，NIAH `2/2` |
| `268K` 中段程式碼編輯拼接（`HYPIC-M5`） | **`73.6 s` TTFT** | 較冷預填充快 **`24.4x`**，`221,760` tok GPU 拼接，`35.0 tok/s` |
| `524K` 即時大海撈針（`524,194` tok，NIAH `2/2`） | **`20.6 tok/s`** | 僅佔 **`1.85 GiB`** `TQ4` KV，`0 MB` swap |
| 相對原生 `MXFP4` 數值偏差 | **`KL = 3.22e-7`** | `top-1` 完全一致 |

> **版本與視覺支援說明**：`OXIL-Q3-MTP`（`44.17 GiB`，適合 64 GB Mac）專注於文字、程式碼、深度推理（`[THINK]`）與工具呼叫（`[TOOL_CALLS]`），刻意省略 `3.11 GiB` 的 30 層視覺 ViT 權重以保留更多長上下文空間。若需原生 30 層視覺 ViT，96 GB 以上 Mac 請使用 `oxil models pull mistral5-native`（官方 `58.94 GiB` `MXFP4+FP8+ViT`）。面向 36–48 GB Mac 的 2-bit / 2.5-bit `FITQ` 格狀量化版本即將上架 [huggingface.co/oxil-engine](https://huggingface.co/oxil-engine)。

## Qwen4 35B-A3B（M1 至 M6 預設 Direct Metal 4）實測數據

於同一台 **M1 Max 64 GB（`Swift-Qwen4-35B-A3B-MLX-4bit` + `DFlash2` + `TQ4`）** 實測：

| 測試項目（M1 Max 64 GB，Direct Metal 4） | 實測成績 | 備註 |
| :--- | :---: | :--- |
| 程式編寫貪婪解碼（`oxil bench`） | **`111.3 tok/s`** | 較 `v0.1.7` 提升 **`+45%`** |
| 單串流峰值解碼速度 | **`181.0 tok/s`** | Direct Metal 4 `L<=16` 無損推測解碼 |
| 連續批次處理 `B=8` 總吞吐量 | **`187.5 tok/s`** | `33.3 GiB` 記憶體佔用，`0 MB` swap |
| Apple10 M5 NAX 統一加速 | **`22` 個 NAX 核心** | 完整涵蓋 `4 / 6 / 8-bit` 仿射量化 |
| `500K` NVMe SSD 冷重啟還原 | **`3.3 s`** | 較冷預填充快 **`307x`** |
| `~1M`（`986.4K`）NVMe SSD 冷重啟還原 | **`24.1 s`** | 較冷預填充快 **`84x`**，`43.2 GB` 記憶體即時執行 |
| `987K` 上下文 `Esc` 取消回溯 | **`0.19 s`** | 零 KV 拷貝檢查點回滾，`2/2` 精確召回 |

## 依 Mac 記憶體容量推薦模型

執行 `oxil doctor` 或 `oxil setup` 會自動偵測晶片與統一記憶體，並列出最合適的設定：

| Mac 統一記憶體 | 推薦 Qwen4 35B 預設 | 推薦 Mistral 5 95B 預設 | 記憶體配置與說明 |
| :--- | :--- | :--- | :--- |
| **`24 GB`** | `oxil models pull qwen4-oq2.5e` | *(規劃更精巧架構)* | 自動啟用 `PLE mmap`（`~14.5 GiB` 啟動，`64K-128K`） |
| **`32-36 GB`** | `swift-qwen4` / `qwen4-oq3e` | *即將推出 `FITQ t2`* | 自動啟用 `PLE mmap`（`17.3-21.3 GiB`，`128K-1M`） |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | *即將推出 `FITQ t2.5`* | `PLE mmap`（`21.3-30 GiB`，`500K-1M`） |
| **`64 GB`** | `oxil models pull swift-qwen4` | `oxil models pull mistral5-q3` | Qwen4 `32.1 GiB` 全駐留；Mistral 5 `44.17 GiB` 零 swap |
| **`96-512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` | 高精度全駐留；Mistral 5 含 30 層視覺 ViT（`58.94 GiB`） |

## 支援 14 款主流 AI 開發代理與桌面應用

OXIL 同時支援原生 **Anthropic `/v1/messages`**（含 `count_tokens`、`thinking` 與 `tool_use`）與 **OpenAI `/v1/chat/completions`** API，並支援 `off / low / medium / high / xhigh / max` 推理強度切換：

- **終端程式代理**：**Claude Code** (`oxil launch claude`) · **OpenCode** (`oxil code .`) · **Aider** (`oxil launch aider`) · **Cline** (`oxil launch cline`) · **Kilo Code** (`oxil launch kilo`) · **OpenClaw** (`oxil launch openclaw`) · **Hermes Agent** (`oxil launch hermes`) · **OpenHands** (`oxil launch openhands`)
- **桌面工具、Web UI 與編輯器**：**OpenCode Desktop** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo Code / Continue** (`oxil launch editor`)

---

- **完整文件、系統架構與重現腳本**：[README.md (English)](../README.md) · [Direct Metal 3/4 引擎技術筆記](DIRECT_METAL_ENGINE.md)
- **官方網站與授權條款**：[https://oxil.dev](https://oxil.dev) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
