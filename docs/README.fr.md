[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | **Français** | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Moteur d'inférence local LLM et VLM bas niveau pour Apple Silicon" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.1.9 : moteur d'inférence local Rust + Direct Metal 4 conçu pour Apple Silicon (M1 à M6).</strong><br />
  Zéro Python · Binaire natif autonome · Licence Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="../README.md">Documentation complète (EN)</a>
</p>

---

## Pourquoi OXIL

Faire tourner des agents de code locaux à très long contexte (`Claude Code`, `OpenCode`, `Aider`, `Cline`) sur un Mac de 24 Go à 512 Go se heurte vite à trois murs : le cache KV non quantifié sature la mémoire et déclenche le swap macOS, la moindre édition au milieu d'un dépôt ou un redémarrage serveur impose plusieurs minutes de pré-calcul, et les graphes génériques sous-exploitent la bande passante Metal.

OXIL lève ces trois verrous en Rust + noyaux Direct Metal 4 écrits à la main : files Metal 4 et ensembles de résidence actifs par défaut de M1 à M6, cache KV `TQ4` 4-bit pour faire tenir 524K à 1M tokens dans 64 Go sans swap, `HotSessionPool`, couture d'édition `HYPIC` et reprise à froid sur `NVMe SSD`.

## Démarrage rapide en 3 commandes

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q3   # ou Qwen4 : oxil models pull swift-qwen4
oxil launch claude             # ou : oxil code .  |  oxil bench --long
```

> `oxil models pull` active automatiquement le modèle téléchargé (avec le draft `DFlash2` intégré pour Qwen4). `oxil launch` et `oxil code` démarrent `oxil-server` en arrière-plan et connectent l'agent automatiquement.

## Mistral 5 Nano (95B-A7B, pur Direct Metal 4) — chiffres vérifiés

Mesuré en conditions réelles sur **Apple M1 Max 64 Go (2021, macOS 27, zéro `libmlx`, tête `MTP depth=3` intégrée, `kv=tq4`)** avec [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP) (`44.17 GiB`) :

| Mesure (M1 Max 64 Go, pur Direct Metal 4) | Résultat | Détail / Mémoire |
| :--- | :---: | :--- |
| Décode `B=1` (`thinking=off`) | **`61.1 tok/s`** | TTFT `310 ms`, zéro token de réflexion parasite |
| Décode `B=1` (`thinking=on`, `MTP depth=3`) | **`42.2 - 52.3 tok/s`** | Spéculation sans perte intégrée (`MTP`) |
| Continuous batching `B=8` (multi-agents) | **`83.7 tok/s`** | `0 MB` swap (`B=4` : `78.8 tok/s`) |
| Chargement à froid (`mmap` zero-copy) | **`1.24 s`** | **`14x`** plus rapide que Python MLX |
| Prefill à froid `16K` (`T=512` MMA groupé) | **`223.3 tok/s`** | **`7.9x`** plus rapide que Python MLX |
| Contexte `128K` (`131 211` tok, NIAH `2/2`) | **`43.0 tok/s`** | Tour 2 `HotSession` **`596 ms`**, `860 MiB` KV, `0 MB` swap |
| Reprise à froid SSD NVMe `268K` (`M5S1`) | **`21.5 s` TTFT** | **`83x`** vs froid, `32.8 tok/s`, NIAH `2/2` |
| Édition milieu de contexte `268K` (`HYPIC-M5`) | **`73.6 s` TTFT** | **`24.4x`** vs froid, `221 760` tok cousus GPU, `35.0 tok/s` |
| `524K` live NIAH (`524 194` tok, `2/2`) | **`20.6 tok/s`** | **`1.85 GiB`** KV `TQ4`, `0 MB` swap |
| Parité numérique vs `MXFP4` natif | **`KL = 3.22e-7`** | `top-1` identique |

> **Pack et Vision** : `OXIL-Q3-MTP` (`44.17 GiB`, pour Mac 64 Go) est dédié au texte, au code, au raisonnement (`[THINK]`) et aux appels d'outils (`[TOOL_CALLS]`), sans les `3.11 GiB` du ViT 30 blocs afin de maximiser la marge mémoire long contexte. Pour la Vision native sur Mac 96 Go+, utilisez `oxil models pull mistral5-native` (`58.94 GiB` officiel `MXFP4+FP8+ViT`). Les packs `FITQ` 2-bit / 2.5-bit pour Mac 36–48 Go arrivent prochainement sur [huggingface.co/oxil-engine](https://huggingface.co/oxil-engine).

## Qwen4 35B-A3B (Direct Metal 4 par défaut M1 à M6) — chiffres vérifiés

Mesuré sur le même **M1 Max 64 Go (`Swift-Qwen4-35B-A3B-MLX-4bit` + `DFlash2` + `TQ4`)** :

| Mesure (M1 Max 64 Go, Direct Metal 4) | Résultat | Notes |
| :--- | :---: | :--- |
| Décode code greedy (`oxil bench`) | **`111.3 tok/s`** | **`+45 %`** par rapport à `v0.1.7` |
| Pic solo moteur | **`181.0 tok/s`** | Direct Metal 4 `L<=16` spéculatif sans perte |
| Continuous batching `B=8` agrégé | **`187.5 tok/s`** | `33.3 GiB` RAM, `0 MB` swap |
| Kernels unifiés Apple10 M5 NAX | **`22` kernels NAX** | Couverture complète affine `4 / 6 / 8-bit` |
| Reprise à froid SSD NVMe `500K` | **`3.3 s`** | **`307x`** plus rapide qu'à froid |
| Reprise à froid SSD NVMe `~1M` (`986.4K`) | **`24.1 s`** | **`84x`** plus rapide, `43.2 GB` RAM en live |
| Annulation `Esc` + rewind à `987K` | **`0.19 s`** | Zéro copie KV, rappel `2/2` exact |

## Matrice par RAM Mac

Exécutez `oxil doctor` ou `oxil setup` pour obtenir la configuration adaptée à votre puce et votre RAM unifiée :

| RAM Mac | Preset Qwen4 35B recommandé | Preset Mistral 5 95B recommandé | Profil mémoire |
| :--- | :--- | :--- | :--- |
| **`24 Go`** | `oxil models pull qwen4-oq2.5e` | *(architectures plus légères à venir)* | `PLE mmap` auto (`~14.5 GiB` boot, `64K-128K`) |
| **`32-36 Go`** | `swift-qwen4` / `qwen4-oq3e` | *`FITQ t2` bientôt disponible* | `PLE mmap` auto (`17.3-21.3 GiB`, `128K-1M`) |
| **`48 Go`** | `swift-qwen4` / `swift-qwen4-6bit` | *`FITQ t2.5` bientôt disponible* | `PLE mmap` (`21.3-30 GiB`, `500K-1M`) |
| **`64 Go`** | `oxil models pull swift-qwen4` | `oxil models pull mistral5-q3` | Qwen4 `32.1 GiB` RAM / Mistral 5 `44.17 GiB` zéro swap |
| **`96-512 Go`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` | Pleine précision en RAM, Mistral 5 avec ViT 30 blocs (`58.94 GiB`) |

## 14 agents de code et applications compatibles en 1 commande

OXIL expose nativement **Anthropic `/v1/messages`** (`count_tokens`, `thinking`, `tool_use`) et **OpenAI `/v1/chat/completions`**, avec contrôle d'effort de raisonnement `off / low / medium / high / xhigh / max` :

- **Agents CLI** : **Claude Code** (`oxil launch claude`) · **OpenCode** (`oxil code .`) · **Aider** (`oxil launch aider`) · **Cline** (`oxil launch cline`) · **Kilo Code** (`oxil launch kilo`) · **OpenClaw** (`oxil launch openclaw`) · **Hermes Agent** (`oxil launch hermes`) · **OpenHands** (`oxil launch openhands`)
- **Apps desktop, Web UI et éditeurs** : **OpenCode Desktop** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo Code / Continue** (`oxil launch editor`)

---

- **Documentation complète et scripts de reproduction** : [README.md (English)](../README.md) · [Notes techniques Direct Metal 3/4](DIRECT_METAL_ENGINE.md)
- **Site officiel et licence** : [https://oxil.dev](https://oxil.dev) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
