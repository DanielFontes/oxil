[English](../README.md) | [简体中文](README.zh-CN.md) | **繁體中文** | [日本語](README.ja.md) | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - 專為 Apple Silicon 打造的底層本地 LLM 與 VLM 推論引擎" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.2.0：專為 Apple Silicon（M1 至 M6）打造的 Rust + Direct Metal 4 本地大語言模型與多模態推論引擎。</strong><br />
  純 Rust · 原生單一執行檔 · Apache-2.0 開源 · <a href="https://oxil.dev">oxil.dev</a> · <a href="https://oxil.dev/leaderboard">Mac 排行榜</a> · <a href="../README.md">完整英文說明</a>
</p>

---

## 為什麼選擇 OXIL（`v0.2.0`）

在配備 8 GB 至 512 GB 統一記憶體的 Mac 上執行超長上下文程式碼代理（`Claude Code`、`OpenCode`、`Aider`、`Cline` 等），往往會遇到三個瓶頸：未量化 KV 快取撐爆記憶體並觸發 macOS 交換檔、修改專案中間檔案或重啟伺服器後被迫重新計算數十萬 Token，以及通用圖形排程無法充分發揮 Metal 頻寬。

OXIL 採用 **純 Rust 與手寫 Direct Metal 4 著色器** 從底層解決這三道高牆：**48 GB Mac 原生運行 Mistral 5 Nano 95B**（`OXIL-Q2.5-FITQ-MTP`，`34.94 GiB`，`0 MB` swap）、全新 **通用 Direct Metal 4 引擎**（**Meta Muse Glimmer 1.5 30B + DFlash2** 與 **Qwen3-4B**，零 `libmlx` 依賴）、**Metal 4 原生語音與影音分析**（**Cohere Transcribe 2.0 Nano**，`912 MB`，EN/FR `0.00% WER`）、可驗證的 **`oxil bench --eval --share`**（`oxil.dev/leaderboard`）與 GPU 量化命令 **`oxil quantize`**。

## 3 個指令快速上手

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q2.5   # 48 GB+（也支援 mistral5-q3、swift-qwen4、glimmer-1.5、qwen3-4b）
oxil launch claude               # 或: oxil code .  |  oxil bench --eval --share  |  oxil bench --long
```

> `oxil models pull` 會自動啟用下載完成的模型（拉取 Qwen4 與 Glimmer 1.5 時自動搭配 `DFlash2` 草稿模型）；`oxil launch` 與 `oxil code` 會自動啟動背景 `oxil-server` 並完成設定。

## Mistral 5 Nano（95B-A7B，純 Direct Metal 4）實測數據

於 **2021 年款 Apple M1 Max 64 GB（macOS 27，零 `libmlx`，內建 `MTP depth=3`，`kv=tq4`）** 實測：

| 測試項目（M1 Max 64 GB，純 Direct Metal 4） | `OXIL-Q2.5-FITQ-MTP`（`34.94 GiB`，48 GB+） | `OXIL-Q3-MTP`（`44.17 GiB`，64 GB+） | 備註 / 記憶體佔用 |
| :--- | :---: | :---: | :--- |
| 確定性品質驗證 `--eval`（程式/數學/工具/NIAH） | **`4/4 QUALITY VERIFIED`** | **`4/4 QUALITY VERIFIED`** | `0 MB` swap · SHA-256 驗證 |
| 4K 留出集 PPL & FP32 KL（對比原生 `63.33 GiB`） | **`5.165` · `0.0704` KL** | `5.247` · `0.0844` KL | FITQ+LDLQ 省 **`9.23 GiB`** 且保真度更高 |
| 官方 `effort=max` 推理基準（`MMLU-Pro`/`AIME25`/`GPQA-D`） | **`85.0%` / `83.3%` / `72.0%`** | — | 完成題：`88.5%` / `100%` / `92.3%`（官方參考 `83%`/`88%`/`81%`） |
| 程式碼解碼（`oxil bench`，greedy / `temp=0.6`） | **`54.0` / `57.2 tok/s`** | **`50.4` / `50.4 tok/s`**（`61.1` off） | `Q2.5-FITQ` 採樣速度領先 Q3 **`+13.5%`** |
| 連續批次處理 `B=4` / `B=8`（多代理並行） | **`81.3` / `83.9 tok/s`** | **`78.8` / `83.7 tok/s`** | `0 MB` swap（`SWARM B=3`: `69.8–70.3 tok/s`） |
| 冷載入 / `16K` 冷預填充 | `2.2 s` · **`205–222.8 tok/s`** | **`1.24 s`**（`14x`）· **`223.3 tok/s`** | 較 Python MLX 快 `7.9x` |
| `128K` 長上下文（NIAH `2/2`，`oxil bench --long`） | **`45.4–53.3 tok/s`** · **`349 ms`** T2 | **`53.2 tok/s`**（`+24%`）· **`348 ms`** T2 | Turn-2 延遲降低 **`-41.6%`**，`0 MB` swap |
| `268K` NVMe SSD（`M5S1`）& 中段編輯（`HYPIC-M5`） | `34.9 ms` `M5S1` · `1.83x` `HYPIC` | **`21.5 s` SSD（`83x`）** · **`73.6 s` HYPIC** | `2/2` 精確召回，`32.8–35.0 tok/s` |
| `524K` 即時大海撈針（`524,194` tok，NIAH `2/2`） | **`23.1 tok/s`**（`130.7` prefill） | **`20.6 tok/s`**（`103.1` prefill） | 僅佔 **`1.85 GiB`** `TQ4` KV，`0 MB` swap |

> **版本與視覺支援說明**：`OXIL-Q2.5-FITQ-MTP`（`34.94 GiB`，48 GB+ Mac）與 `OXIL-Q3-MTP`（`44.17 GiB`，64 GB+ Mac）專注於文字、程式碼、深度推理（`[THINK]`）與工具呼叫（`[TOOL_CALLS]`）。若需原生 30 層視覺 ViT，96 GB 以上 Mac 請使用 `oxil models pull mistral5-native`（`58.94 GiB`）。

## Qwen4 35B、通用 Metal 4 引擎（`Glimmer 1.5`、`Qwen3-4B`）與原生影音

於同一台 **M1 Max 64 GB（Direct Metal 4，`kv=tq4`，`0 MB` swap）** 實測：

| 模型 / 引擎（`v0.2.0`，M1 Max 64 GB） | 解碼 / 預填充速度 | 記憶體 / 上下文 | 品質驗證與說明 |
| :--- | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B`**（`4-bit` + `DFlash2`） | **`114.6–116.9 tok/s`**（`181` 峰值，**`189.6`** `B=8`） | `1M` 即時（`41.4 GiB`）· `500K` SSD `3.3 s` | **`4/4 QUALITY VERIFIED`** · `128K` `68.2 tok/s` · `0.19 s` Esc |
| **`Meta Muse Glimmer 1.5 30B`** + `DFlash2`（通用 Metal 4） | **`31.6–36.7 tok/s`**（**`49.3`** `B=8`，`42.1` 工具） | `13.6 GiB` RAM · `26K`/`110K` NIAH `2/2` | **`4/4 QUALITY VERIFIED`** · `99.7%` `HotFork` · 零 `libmlx` |
| **`Qwen3-4B-4bit`**（通用 Metal 4，`< 24 GB` Mac） | **`70.6–73.4 tok/s`**（**`235.6`** `B=8`）· `313` prefill | `2.78 GiB` RAM · `2.07 s` 載入 · `106 ms` TTFT | **`4/4 QUALITY VERIFIED`** · `211 ms` Turn-2 · 零 `libmlx` |
| **`Cohere Transcribe 2.0 Nano`**（原生 Metal 4 ASR） | **`0.48–1.42 s`** 延遲 | **閒置 `0 MiB`**（`912 MB` 按需載入） | **`0.00% WER`**（FLEURS EN/FR）· 端對端 `video_url` 與 `input_audio` |

## 依 Mac 記憶體容量推薦模型（`oxil doctor` / `oxil setup`）

| Mac 統一記憶體 | 推薦 Qwen4 / 通用引擎預設 | 推薦 Mistral 5 95B 預設 | 記憶體配置與說明 |
| :--- | :--- | :--- | :--- |
| **`8–18 GB`** | `oxil models pull qwen3-4b`（`2.8 GiB`） | — | 純 Direct Metal 4（零 `libmlx`，`71–73 tok/s`） |
| **`24 GB`** | `qwen4-oq2.5e`（`14.5 GiB`）或 `glimmer-1.5`（`13.6 GiB`） | — | 自動啟用 `PLE mmap`（`64K–128K`，零 swap） |
| **`32–36 GB`** | `swift-qwen4`（`21.3 GiB`）或 `glimmer-1.5`（`13.6 GiB`） | — | 自動啟用 `PLE mmap`（`128K–1M`） |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | **`oxil models pull mistral5-q2.5`**（`34.94 GiB`） | FITQ+LDLQ `128K–524K` 零 swap |
| **`64 GB`** | `oxil models pull swift-qwen4`（`32.1 GiB`） | `mistral5-q2.5`（`34.9 GiB`）或 `mistral5-q3`（`44.2 GiB`） | Qwen4 `1M` / Mistral 5 `524K` 零 swap |
| **`96–512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native`（`58.94 GiB`） | 高精度全駐留 + 30 層視覺 ViT |

## 開發代理生態、GPU 量化器與 Mac 排行榜

- **支援 14+ 款主流 AI 開發代理與桌面應用**（原生 Anthropic `/v1/messages` + OpenAI `/v1/chat/completions`，支援 `off / low / medium / high / xhigh / max` 推理強度）：**Claude Code** (`oxil launch claude`) · **GitHub Copilot CLI** (`oxil launch copilot`) · **OpenCode** (`oxil code .`) · **Aider** · **Cline** · **Kilo Code** · **OpenClaw** · **Hermes** · **OpenHands** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo / Continue** (`oxil launch editor`)。
- **確定性評測與可分享排行榜**：執行 `oxil bench --eval --share` 完成 4 項品質驗證並選擇性提交帶 SHA-256 驗證的成績至 [oxil.dev/leaderboard](https://oxil.dev/leaderboard)（無本機路徑或隱私資料）。
- **本機 Metal 4 GPU 量化器**：`oxil quantize <in> <out> --preset 48gb`（或 `m5-q3-mixed`，支援 `--dry-run`）。

---

- **完整文件、系統架構與重現腳本**：[README.md (English)](../README.md) · [Direct Metal 3/4 引擎技術筆記](DIRECT_METAL_ENGINE.md)
- **官方網站與授權條款**：[https://oxil.dev](https://oxil.dev) · [Mac 排行榜](https://oxil.dev/leaderboard) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
