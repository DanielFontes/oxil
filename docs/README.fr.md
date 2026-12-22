[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | **Français** | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Moteur d'inférence local LLM et VLM bas niveau pour Apple Silicon" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.2.0 : moteur d'inférence local Rust + Direct Metal 4 conçu pour Apple Silicon (M1 à M6).</strong><br />
  Pur Rust · Binaire natif autonome · Licence Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="https://oxil.dev/leaderboard">Classement Mac</a> · <a href="../README.md">Documentation complète (EN)</a>
</p>

---

## Pourquoi OXIL (`v0.2.0`)

Faire tourner des agents de code locaux à très long contexte (`Claude Code`, `OpenCode`, `Aider`, `Cline`) sur un Mac de 8 Go à 512 Go se heurte vite à trois murs : le cache KV non quantifié sature la mémoire et déclenche le swap macOS, la moindre édition au milieu d'un dépôt ou un redémarrage serveur impose plusieurs minutes de pré-calcul, et les graphes génériques sous-exploitent la bande passante Metal.

OXIL lève ces trois verrous en **Rust + noyaux Direct Metal 4** écrits à la main : **Mistral 5 Nano 95B dès 48 Go de RAM** (`OXIL-Q2.5-FITQ-MTP`, `34.94 GiB`, `0 MB` swap), **moteur universel Direct Metal 4** (**Meta Muse Glimmer 1.5 30B + DFlash2** et **Qwen3-4B**, sans `libmlx`), **audio et vidéo-avec-audio natifs Metal 4** (**Cohere Transcribe 2.0 Nano**, `912 MB`, `0.00% WER` EN/FR), **`oxil bench --eval --share`** (`oxil.dev/leaderboard`), et le quantizer GPU **`oxil quantize`**.

## Démarrage rapide en 3 commandes

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q2.5   # 48 Go+ (ou mistral5-q3 64 Go+, swift-qwen4, glimmer-1.5, qwen3-4b)
oxil launch claude               # ou : oxil code .  |  oxil bench --eval --share  |  oxil bench --long
```

> `oxil models pull` active automatiquement le modèle téléchargé (avec le draft `DFlash2` intégré pour Qwen4 et Glimmer 1.5). `oxil launch` et `oxil code` démarrent `oxil-server` en arrière-plan et connectent l'agent automatiquement.

## Mistral 5 Nano (95B-A7B, pur Direct Metal 4) — chiffres vérifiés

Mesuré en conditions réelles sur **Apple M1 Max 64 Go (2021, macOS 27, zéro `libmlx`, tête `MTP depth=3` intégrée, `kv=tq4`)** :

| Mesure (M1 Max 64 Go, pur Direct Metal 4) | `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 Go+) | `OXIL-Q3-MTP` (`44.17 GiB`, 64 Go+) | Détail / Mémoire |
| :--- | :---: | :---: | :--- |
| Vérification qualité `--eval` (`code`, `math`, `tool`, `NIAH`) | **`4/4 QUALITY VERIFIED`** | **`4/4 QUALITY VERIFIED`** | `0 MB` swap · preuve SHA-256 |
| PPL 4K tokens & KL FP32 vs `MXFP4` natif (`63.33 GiB`) | **`5.165` · `0.0704` KL** | `5.247` · `0.0844` KL | FITQ+LDLQ bat Q3 affine à **`-9.23 GiB`** RAM |
| Parité raisonnement `effort=max` (`MMLU-Pro` / `AIME25` / `GPQA-D`) | **`85.0%` / `83.3%` / `72.0%`** | — | Complétés : `88.5%` / `100%` / `92.3%` (réf : `83%`/`88%`/`81%`) |
| Décode code (`oxil bench`, greedy / `temp=0.6`) | **`54.0` / `57.2 tok/s`** | **`50.4` / `50.4 tok/s`** (`61.1` off) | `Q2.5-FITQ` est **`+13.5%`** plus rapide en sampled |
| Continuous batching `B=4` / `B=8` | **`81.3` / `83.9 tok/s`** | **`78.8` / `83.7 tok/s`** | `0 MB` swap (`SWARM B=3` : `69.8–70.3 tok/s`) |
| Chargement à froid / Prefill `16K` | `2.2 s` · **`205–222.8 tok/s`** | **`1.24 s`** (`14x`) · **`223.3 tok/s`** | `7.9x` plus rapide que Python MLX |
| Contexte `128K` (NIAH `2/2`, `oxil bench --long`) | **`45.4–53.3 tok/s`** · **`349 ms`** T2 | **`53.2 tok/s`** (`+24%`) · **`348 ms`** T2 | Latence Tour 2 réduite de **`-41.6%`**, `0 MB` swap |
| `268K` NVMe SSD (`M5S1`) & Mid-Edit (`HYPIC-M5`) | `34.9 ms` `M5S1` · `1.83x` `HYPIC` | **`21.5 s` SSD (`83x`)** · **`73.6 s` HYPIC** | Rappel `2/2`, `32.8–35.0 tok/s` |
| `524K` live NIAH (`524 194` tok, `2/2`) | **`23.1 tok/s`** (`130.7` prefill) | **`20.6 tok/s`** (`103.1` prefill) | **`1.85 GiB`** KV `TQ4`, `0 MB` swap |

> **Pack et Vision** : `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, Mac 48 Go+) et `OXIL-Q3-MTP` (`44.17 GiB`, Mac 64 Go+) sont dédiés au texte, code, raisonnement (`[THINK]`) et appels d'outils (`[TOOL_CALLS]`). Pour la Vision ViT 30 blocs native sur Mac 96 Go+, utilisez `oxil models pull mistral5-native` (`58.94 GiB`).

## Qwen4 35B, Moteur Universel Metal 4 (`Glimmer 1.5`, `Qwen3-4B`) & Audio/Vidéo

Mesuré sur le même **M1 Max 64 Go (Direct Metal 4, `kv=tq4`, `0 MB` swap)** :

| Modèle / Pipeline (`v0.2.0`, M1 Max 64 Go) | Décode / Prefill | Mémoire / Contexte | Qualité / Notes |
| :--- | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B`** (`4-bit` + `DFlash2`) | **`114.6–116.9 tok/s`** (`181` pic, **`189.6`** `B=8`) | `1M` live (`41.4 GiB`) · `500K` SSD `3.3 s` | **`4/4 QUALITY VERIFIED`** · `128K` `68.2 tok/s` · `0.19 s` Esc |
| **`Meta Muse Glimmer 1.5 30B`** + `DFlash2` (Universel Metal 4) | **`31.6–36.7 tok/s`** (**`49.3`** `B=8`, `42.1` tools) | `13.6 GiB` RAM · `26K`/`110K` NIAH `2/2` | **`4/4 QUALITY VERIFIED`** · `99.7%` `HotFork` · `0` `libmlx` |
| **`Qwen3-4B-4bit`** (Universel Metal 4, `< 24 Go`) | **`70.6–73.4 tok/s`** (**`235.6`** `B=8`) · `313` prefill | `2.78 GiB` RAM · `2.07 s` load · `106 ms` TTFT | **`4/4 QUALITY VERIFIED`** · `211 ms` Turn-2 · `0` `libmlx` |
| **`Cohere Transcribe 2.0 Nano`** (ASR natif Metal 4) | **`0.48–1.42 s`** latence | **`0 MiB` au repos** (`912 MB` lazy) | **`0.00% WER`** FLEURS EN/FR · `video_url` & `input_audio` E2E |

## Matrice par RAM Mac (`oxil doctor` / `oxil setup`)

| RAM Mac | Preset Qwen4 / Universel recommandé | Preset Mistral 5 95B recommandé | Profil mémoire |
| :--- | :--- | :--- | :--- |
| **`8–18 Go`** | `oxil models pull qwen3-4b` (`2.8 GiB`) | — | Pur Direct Metal 4 (`0` `libmlx`, `71–73 tok/s`) |
| **`24 Go`** | `qwen4-oq2.5e` (`14.5 GiB`) ou `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` auto (`64K–128K`, `0 MB` swap) |
| **`32–36 Go`** | `swift-qwen4` (`21.3 GiB`) ou `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` auto (`128K–1M`) |
| **`48 Go`** | `swift-qwen4` / `swift-qwen4-6bit` | **`oxil models pull mistral5-q2.5`** (`34.94 GiB`) | FITQ+LDLQ `128K–524K` en `0 MB` swap |
| **`64 Go`** | `oxil models pull swift-qwen4` (`32.1 GiB`) | `mistral5-q2.5` (`34.9 GiB`) ou `mistral5-q3` (`44.2 GiB`) | `1M` Qwen4 / `524K` Mistral 5 zéro swap |
| **`96–512 Go`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` (`58.94 GiB`) | Pleine précision RAM + ViT 30 blocs |

## Agents de code, Quantizer GPU & Classement Mac

- **14+ agents & apps en 1 commande** (natif Anthropic `/v1/messages` + OpenAI `/v1/chat/completions`, effort `off / low / medium / high / xhigh / max`) : **Claude Code** (`oxil launch claude`) · **GitHub Copilot CLI** (`oxil launch copilot`) · **OpenCode** (`oxil code .`) · **Aider** · **Cline** · **Kilo Code** · **OpenClaw** · **Hermes** · **OpenHands** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo / Continue** (`oxil launch editor`).
- **Évaluation & classement vérifié** : `oxil bench --eval --share` exécute 4 tests déterministes (code, maths décimales, JSON outil, mini-NIAH) et publie un résultat signé SHA-256 sur [oxil.dev/leaderboard](https://oxil.dev/leaderboard) (opt-in, zéro chemin local).
- **Quantization locale Metal 4** : `oxil quantize <in> <out> --preset 48gb` (ou `m5-q3-mixed`) quantifie vos checkpoints sur GPU Apple Silicon (`--dry-run` disponible).

---

- **Documentation complète et scripts de reproduction** : [README.md (English)](../README.md) · [Notes techniques Direct Metal 3/4](DIRECT_METAL_ENGINE.md)
- **Site officiel et licence** : [https://oxil.dev](https://oxil.dev) · [Classement Mac](https://oxil.dev/leaderboard) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
