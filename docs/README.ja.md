[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | **日本語** | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Apple Silicon 向け低レイヤー LLM / VLM 推論エンジン" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.2.0：Apple Silicon（M1〜M6）の性能を引き出す Rust + Direct Metal 4 ローカル LLM・VLM 推論エンジン。</strong><br />
  純粋 Rust · 単一ネイティブバイナリ · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="https://oxil.dev/leaderboard">Mac リーダーボード</a> · <a href="../README.md">英語の完全版 README</a>
</p>

---

## OXIL の特長（`v0.2.0`）

8 GB〜512 GB の Mac で長文コンテキストのコーディングエージェント（`Claude Code`、`OpenCode`、`Aider`、`Cline` など）をローカル実行すると、非量子化 KV キャッシュによるスワップ発生、ファイル途中編集やサーバー再起動時の長時間リプリフィル、汎用グラフ実行のオーバーヘッドという 3 つの壁にぶつかります。

OXIL は **純粋 Rust と手書きの Direct Metal 4 カーネル** でこれらを根本解決します。**48 GB Mac 対応の Mistral 5 Nano 95B**（`OXIL-Q2.5-FITQ-MTP`、`34.94 GiB`、スワップ 0）、新設の **汎用 Direct Metal 4 エンジン**（**Meta Muse Glimmer 1.5 30B + DFlash2** / **Qwen3-4B**、`libmlx` 不使用）、**Metal 4 ネイティブ音声・動画（音声付き）解析**（**Cohere Transcribe 2.0 Nano**、`912 MB`、EN/FR `0.00% WER`）、SHA-256 検証付き **`oxil bench --eval --share`**（`oxil.dev/leaderboard`）、GPU 量子化 CLI **`oxil quantize`** を搭載しています。

## 3 コマンドでクイックスタート

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q2.5   # 48 GB+（mistral5-q3 / swift-qwen4 / glimmer-1.5 / qwen3-4b も対応）
oxil launch claude               # その他: oxil code .  |  oxil bench --eval --share  |  oxil bench --long
```

> `oxil models pull` はモデル取得後に自動で有効化します（Qwen4・Glimmer 1.5 取得時は `DFlash2` ドラフトモデルも自動導入）。`oxil launch` と `oxil code` はバックグラウンドで `oxil-server` を起動し、エージェント接続まで自動設定します。

## Mistral 5 Nano（95B-A7B・純粋 Direct Metal 4）実測ベンチマーク

**Apple M1 Max 64 GB（2021、macOS 27、`libmlx` 不使用、内蔵 `MTP depth=3`、`kv=tq4`）** での実測値：

| ベンチマーク項目（M1 Max 64 GB・純粋 Direct Metal 4） | `OXIL-Q2.5-FITQ-MTP`（`34.94 GiB`・48 GB+） | `OXIL-Q3-MTP`（`44.17 GiB`・64 GB+） | 比較 / メモリ消費 |
| :--- | :---: | :---: | :--- |
| 決定的品質検証 `--eval`（コード/数学/ツール/NIAH） | **`4/4 QUALITY VERIFIED`** | **`4/4 QUALITY VERIFIED`** | `0 MB` swap · SHA-256 署名 |
| 4K 評価 PPL & FP32 KL（ネイティブ `63.33 GiB` 比） | **`5.165` · `0.0704` KL** | `5.247` · `0.0844` KL | FITQ+LDLQ が **`-9.23 GiB`** で Q3 より高精度 |
| 公式 `effort=max` 推論ベンチ（`MMLU-Pro`/`AIME25`/`GPQA-D`） | **`85.0%` / `83.3%` / `72.0%`** | — | 完了分：`88.5%` / `100%` / `92.3%`（公式参照 `83%`/`88%`/`81%`） |
| コーディング生成（`oxil bench`、greedy / `temp=0.6`） | **`54.0` / `57.2 tok/s`** | **`50.4` / `50.4 tok/s`**（`61.1` off） | `Q2.5-FITQ` は sampled で Q3 より **`+13.5%`** 高速 |
| 連続バッチ処理 `B=4` / `B=8`（並列エージェント） | **`81.3` / `83.9 tok/s`** | **`78.8` / `83.7 tok/s`** | `0 MB` swap（`SWARM B=3`: `69.8–70.3 tok/s`） |
| コールドロード / `16K` プリフィル | `2.2 s` · **`205–222.8 tok/s`** | **`1.24 s`**（`14x`）· **`223.3 tok/s`** | Python MLX 比 `7.9x` 高速 |
| `128K` 長文コンテキスト（NIAH `2/2`、`bench --long`） | **`45.4–53.3 tok/s`** · **`349 ms`** T2 | **`53.2 tok/s`**（`+24%`）· **`348 ms`** T2 | Turn-2 遅延 **`-41.6%`**、`0 MB` swap |
| `268K` NVMe SSD（`M5S1`）& 途中編集（`HYPIC-M5`） | `34.9 ms` `M5S1` · `1.83x` `HYPIC` | **`21.5 s` SSD（`83x`）** · **`73.6 s` HYPIC** | NIAH `2/2`、`32.8–35.0 tok/s` |
| `524K` ライブ NIAH（`524,194` tok、`2/2` 正解） | **`23.1 tok/s`**（`130.7` prefill） | **`20.6 tok/s`**（`103.1` prefill） | `TQ4` KV **`1.85 GiB`**、`0 MB` swap |

> **パック構成と Vision**：`OXIL-Q2.5-FITQ-MTP`（`34.94 GiB`・48 GB+ Mac）と `OXIL-Q3-MTP`（`44.17 GiB`・64 GB+ Mac）はテキスト・コード・推論・ツール呼び出し専用です。ネイティブ 30 ブロック Vision ViT が必要な 96 GB 以上 Mac では `oxil models pull mistral5-native`（`58.94 GiB`）をご利用ください。

## Qwen4 35B・汎用 Metal 4 エンジン（`Glimmer 1.5`・`Qwen3-4B`）・ネイティブ音声/動画

同一の **M1 Max 64 GB（Direct Metal 4、`kv=tq4`、`0 MB` swap）** での実測値：

| モデル / エンジン（`v0.2.0`・M1 Max 64 GB） | デコード / プリフィル速度 | メモリ / コンテキスト | 品質検証・補足 |
| :--- | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B`**（`4-bit` + `DFlash2`） | **`114.6–116.9 tok/s`**（`181` 最大、**`189.6`** `B=8`） | `1M` ライブ（`41.4 GiB`）· `500K` SSD `3.3 s` | **`4/4 QUALITY VERIFIED`** · `128K` `68.2 tok/s` · `0.19 s` Esc |
| **`Meta Muse Glimmer 1.5 30B`** + `DFlash2`（汎用 Metal 4） | **`31.6–36.7 tok/s`**（**`49.3`** `B=8`、`42.1` ツール） | `13.6 GiB` RAM · `26K`/`110K` NIAH `2/2` | **`4/4 QUALITY VERIFIED`** · `99.7%` `HotFork` · `libmlx` 不使用 |
| **`Qwen3-4B-4bit`**（汎用 Metal 4・`< 24 GB` Mac） | **`70.6–73.4 tok/s`**（**`235.6`** `B=8`）· `313` prefill | `2.78 GiB` RAM · `2.07 s` 起動 · `106 ms` TTFT | **`4/4 QUALITY VERIFIED`** · `211 ms` Turn-2 · `libmlx` 不使用 |
| **`Cohere Transcribe 2.0 Nano`**（Metal 4 ASR） | **`0.48–1.42 s`** 応答 | **待機 `0 MiB`**（`912 MB` 遅延ロード） | **`0.00% WER`**（FLEURS EN/FR）· `video_url` & `input_audio` E2E |

## Mac メモリ容量別のおすすめ構成（`oxil doctor` / `oxil setup`）

| Mac メモリ | おすすめ Qwen4 / 汎用モデル | おすすめ Mistral 5 95B | メモリ運用メモ |
| :--- | :--- | :--- | :--- |
| **`8–18 GB`** | `oxil models pull qwen3-4b`（`2.8 GiB`） | — | 純粋 Direct Metal 4（`libmlx` 不使用、`71–73 tok/s`） |
| **`24 GB`** | `qwen4-oq2.5e`（`14.5 GiB`）または `glimmer-1.5`（`13.6 GiB`） | — | `PLE mmap` 自動適用（`64K–128K`、スワップ 0） |
| **`32–36 GB`** | `swift-qwen4`（`21.3 GiB`）または `glimmer-1.5`（`13.6 GiB`） | — | `PLE mmap` 自動適用（`128K–1M`） |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | **`oxil models pull mistral5-q2.5`**（`34.94 GiB`） | FITQ+LDLQ `128K–524K` スワップ 0 |
| **`64 GB`** | `oxil models pull swift-qwen4`（`32.1 GiB`） | `mistral5-q2.5`（`34.9 GiB`）または `mistral5-q3`（`44.2 GiB`） | Qwen4 `1M` / Mistral 5 `524K` スワップ 0 |
| **`96–512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native`（`58.94 GiB`） | フル RAM 常駐 + 30 ブロック Vision ViT |

## 対応エージェント・GPU 量子化 CLI・リーダーボード

- **14+ のコーディングエージェント・デスクトップアプリ対応**（ネイティブ Anthropic `/v1/messages` + OpenAI `/v1/chat/completions`、`off / low / medium / high / xhigh / max` 推論レベル制御）：**Claude Code** (`oxil launch claude`) · **GitHub Copilot CLI** (`oxil launch copilot`) · **OpenCode** (`oxil code .`) · **Aider** · **Cline** · **Kilo Code** · **OpenClaw** · **Hermes** · **OpenHands** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo / Continue** (`oxil launch editor`)。
- **検証済み評価 & Mac リーダーボード**：`oxil bench --eval --share` で 4 種の品質ゲートを自動検証し、SHA-256 証明付きスコアを [oxil.dev/leaderboard](https://oxil.dev/leaderboard) へオプトイン投稿可能（ローカルパス・個人情報ゼロ）。
- **ローカル Metal 4 量子化 CLI**：`oxil quantize <in> <out> --preset 48gb`（または `m5-q3-mixed`、`--dry-run` 対応）。

---

- **詳細な技術ドキュメント・再現手順**：[README.md (English)](../README.md) · [Direct Metal 3/4 エンジン解説](DIRECT_METAL_ENGINE.md)
- **公式サイト・ライセンス**：[https://oxil.dev](https://oxil.dev) · [Mac リーダーボード](https://oxil.dev/leaderboard) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
