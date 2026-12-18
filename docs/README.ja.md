[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | **日本語** | [한국어](README.ko.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Apple Silicon 向け低レイヤー LLM / VLM 推論エンジン" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.1.9：Apple Silicon（M1〜M6）の性能を引き出す Rust + Direct Metal 4 ローカル LLM・VLM 推論エンジン。</strong><br />
  Python 不要 · 単一ネイティブバイナリ · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="../README.md">英語の完全版 README</a>
</p>

---

## OXIL の特長

24 GB〜512 GB の Mac で長文コンテキストのコーディングエージェント（`Claude Code`、`OpenCode`、`Aider`、`Cline` など）をローカル実行すると、非量子化 KV キャッシュによるスワップ発生、ファイル途中編集やサーバー再起動時の長時間リプリフィル、汎用グラフ実行のオーバーヘッドという 3 つの壁にぶつかります。

OXIL は Rust と手書きの Direct Metal 4 カーネルでこの 3 つを根本から解決します。M1〜M6 すべてで Metal 4 キューと常駐レジデンシーセットを標準有効化し、`TQ4` 4-bit KV キャッシュ、`HotSessionPool`、`HYPIC` 途中編集ステッチ、および `NVMe SSD` コールドリストアにより、64 GB の Mac でも 524K〜1M トークンの実戦的なローカルエージェント環境を実現します。

## 3 コマンドでクイックスタート

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q3   # Qwen4 の場合: oxil models pull swift-qwen4
oxil launch claude             # その他: oxil code .  |  oxil bench --long
```

> `oxil models pull` はモデル取得後に自動で有効化します（Qwen4 取得時は `DFlash2` ドラフトモデルも自動導入）。`oxil launch` と `oxil code` はバックグラウンドで `oxil-server` を起動し、エージェント接続まで自動設定します。

## Mistral 5 Nano（95B-A7B・純粋 Direct Metal 4）実測ベンチマーク

**Apple M1 Max 64 GB（2021、macOS 27、`libmlx` 不使用、内蔵 `MTP depth=3`、`kv=tq4`）** で [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP)（`44.17 GiB`）を実測した結果です：

| ベンチマーク項目（M1 Max 64 GB・純粋 Direct Metal 4） | 実測値 | 比較 / メモリ消費 |
| :--- | :---: | :--- |
| シングルストリーム生成 `B=1`（`thinking=off`） | **`61.1 tok/s`** | TTFT `310 ms`、不要な思考トークン 0 |
| シングルストリーム生成 `B=1`（`thinking=on`、`MTP depth=3`） | **`42.2 - 52.3 tok/s`** | 内蔵 `MTP` によるロスレス投機デコード |
| 連続バッチ処理 `B=8`（マルチエージェント並列） | **`83.7 tok/s`** | `0 MB` swap（`B=4`: `78.8 tok/s`） |
| コールドロード時間（ゼロコピー `mmap`） | **`1.24 s`** | Python MLX 比 **`14x`** 高速 |
| `16K` コールドプリフィル（`T=512` グループ化 MMA） | **`223.3 tok/s`** | Python MLX 比 **`7.9x`** 高速 |
| `128K` 長文コンテキスト（`131,211` tok、NIAH `2/2`） | **`43.0 tok/s`** | Turn-2 ホットセッション **`596 ms`**、`860 MiB` KV、`0 MB` swap |
| `268K` NVMe SSD コールド再起動復元（`M5S1`） | **`21.5 s` TTFT** | コールド比 **`83x`** 高速、`32.8 tok/s`、NIAH `2/2` |
| `268K` 途中編集ステッチ（`HYPIC-M5`） | **`73.6 s` TTFT** | コールド比 **`24.4x`** 高速、`221,760` tok GPU ステッチ、`35.0 tok/s` |
| `524K` ライブ NIAH（`524,194` tok、`2/2` 正解） | **`20.6 tok/s`** | `TQ4` KV わずか **`1.85 GiB`**、`0 MB` swap |
| ネイティブ `MXFP4` との数値精度差 | **`KL = 3.22e-7`** | `top-1` 完全一致 |

> **パック構成と Vision について**：`OXIL-Q3-MTP`（`44.17 GiB`・64 GB Mac 向け）はテキスト・コード・推論（`[THINK]`）・ツール呼び出し（`[TOOL_CALLS]`）専用に最適化されており、長文コンテキスト用の空きメモリを確保するため `3.11 GiB` の 30 ブロック Vision ViT 重みは含みません。ネイティブ Vision が必要な 96 GB 以上の Mac では `oxil models pull mistral5-native`（公式 `58.94 GiB` `MXFP4+FP8+ViT`）を利用してください。36〜48 GB Mac 向けの 2-bit / 2.5-bit `FITQ` パックも [huggingface.co/oxil-engine](https://huggingface.co/oxil-engine) で順次公開予定です。

## Qwen4 35B-A3B（M1〜M6 標準 Direct Metal 4）実測ベンチマーク

同一の **M1 Max 64 GB（`Swift-Qwen4-35B-A3B-MLX-4bit` + `DFlash2` + `TQ4`）** での実測値：

| ベンチマーク項目（M1 Max 64 GB・Direct Metal 4） | 実測値 | 補足 |
| :--- | :---: | :--- |
| コーディング Greedy デコード（`oxil bench`） | **`111.3 tok/s`** | `v0.1.7` 比 **`+45%`** |
| ソロ最大デコード速度 | **`181.0 tok/s`** | Direct Metal 4 `L<=16` ロスレス投機デコード |
| 連続バッチ処理 `B=8` 合計スループット | **`187.5 tok/s`** | `33.3 GiB` RAM、`0 MB` swap |
| Apple10 M5 NAX 統合カーネル | **`22` カーネル** | `4 / 6 / 8-bit` アフィン量子化を網羅 |
| `500K` NVMe SSD コールド再開 | **`3.3 s`** | コールド比 **`307x`** 高速 |
| `~1M`（`986.4K`）NVMe SSD コールド再開 | **`24.1 s`** | コールド比 **`84x`** 高速、`43.2 GB` RAM でライブ動作 |
| `987K` での `Esc` キャンセル巻き戻し | **`0.19 s`** | KV コピー 0 のチェックポイント復帰、`2/2` 正解 |

## Mac メモリ容量別のおすすめ構成

`oxil doctor` または `oxil setup` を実行すると、搭載チップとユニファイドメモリに応じた推奨構成を自動案内します：

| Mac メモリ | おすすめ Qwen4 35B | おすすめ Mistral 5 95B | メモリ運用メモ |
| :--- | :--- | :--- | :--- |
| **`24 GB`** | `oxil models pull qwen4-oq2.5e` | *(より小型なモデルを今後対応)* | `PLE mmap` 自動適用（起動 `~14.5 GiB`、`64K-128K`） |
| **`32-36 GB`** | `swift-qwen4` / `qwen4-oq3e` | *`FITQ t2` 近日公開* | `PLE mmap` 自動適用（`17.3-21.3 GiB`、`128K-1M`） |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | *`FITQ t2.5` 近日公開* | `PLE mmap`（`21.3-30 GiB`、`500K-1M`） |
| **`64 GB`** | `oxil models pull swift-qwen4` | `oxil models pull mistral5-q3` | Qwen4 `32.1 GiB` RAM 常駐 / Mistral 5 `44.17 GiB` スワップ 0 |
| **`96-512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` | フル RAM 常駐、Mistral 5 は 30 ブロック Vision ViT 付き（`58.94 GiB`） |

## 対応する 14 のコーディングエージェント・デスクトップアプリ

ネイティブ **Anthropic `/v1/messages`**（`count_tokens`・`thinking`・`tool_use` 対応）と **OpenAI `/v1/chat/completions`** の両方を提供し、`off / low / medium / high / xhigh / max` の推論レベル制御に対応しています：

- **CLI コーディングエージェント**：**Claude Code** (`oxil launch claude`) · **OpenCode** (`oxil code .`) · **Aider** (`oxil launch aider`) · **Cline** (`oxil launch cline`) · **Kilo Code** (`oxil launch kilo`) · **OpenClaw** (`oxil launch openclaw`) · **Hermes Agent** (`oxil launch hermes`) · **OpenHands** (`oxil launch openhands`)
- **デスクトップアプリ・Web UI・エディタ**：**OpenCode Desktop** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo Code / Continue** (`oxil launch editor`)

---

- **詳細な技術ドキュメント・再現手順**：[README.md (English)](../README.md) · [Direct Metal 3/4 エンジン解説](DIRECT_METAL_ENGINE.md)
- **公式サイト・ライセンス**：[https://oxil.dev](https://oxil.dev) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
