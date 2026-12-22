[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | **한국어** | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Apple Silicon용 로우레벨 로컬 LLM 및 VLM 추론 엔진" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.2.0: Apple Silicon(M1~M6)의 한계를 끌어내는 Rust + Direct Metal 4 로컬 LLM·VLM 추론 엔진.</strong><br />
  순수 Rust · 단일 네이티브 바이너리 · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="https://oxil.dev/leaderboard">Mac 리더보드</a> · <a href="../README.md">영문 전체 README</a>
</p>

---

## 왜 OXIL인가 (`v0.2.0`)

8 GB~512 GB 통합 메모리 Mac에서 장문 컨텍스트 코딩 에이전트(`Claude Code`, `OpenCode`, `Aider`, `Cline` 등)를 로컬로 돌리면 비양자화 KV 캐시로 인한 macOS 스왑 폭주, 파일 중간 수정이나 서버 재시작 시 긴 재프리필 대기, 범용 그래프 디스패치 오버헤드라는 세 장벽에 부딪힙니다.

OXIL은 **순수 Rust + 수작업 Direct Metal 4 셰이더**로 이를 해결합니다: **48 GB Mac용 Mistral 5 Nano 95B** (`OXIL-Q2.5-FITQ-MTP`, `34.94 GiB`, `0 MB` swap), 새로운 **범용 Direct Metal 4 엔진** (**Meta Muse Glimmer 1.5 30B + DFlash2**, **Qwen3-4B**, `libmlx` 미사용), **네이티브 Metal 4 음성·영상(오디오 포함) 분석** (**Cohere Transcribe 2.0 Nano**, `912 MB`, EN/FR `0.00% WER`), SHA-256 검증 **`oxil bench --eval --share`** (`oxil.dev/leaderboard`), 그리고 GPU 양자화 CLI **`oxil quantize`**를 제공합니다.

## 3줄 빠른 시작

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q2.5   # 48 GB+ (mistral5-q3, swift-qwen4, glimmer-1.5, qwen3-4b 지원)
oxil launch claude               # 또는: oxil code .  |  oxil bench --eval --share  |  oxil bench --long
```

> `oxil models pull`은 다운로드 직후 체크포인트를 자동 활성화합니다(Qwen4 및 Glimmer 1.5는 `DFlash2` 드래프터 자동 포함). `oxil launch`와 `oxil code`는 백그라운드 `oxil-server` 구동과 에이전트 연결을 한 번에 처리합니다.

## Mistral 5 Nano (95B-A7B, 순수 Direct Metal 4) 실측 벤치마크

**2021 Apple M1 Max 64 GB (macOS 27, `libmlx` 미사용, 내장 `MTP depth=3`, `kv=tq4`)** 기준 실측치:

| 벤치마크 항목 (M1 Max 64 GB, 순수 Direct Metal 4) | `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 GB+) | `OXIL-Q3-MTP` (`44.17 GiB`, 64 GB+) | 비교 / 메모리 |
| :--- | :---: | :---: | :--- |
| 결정적 품질 검증 `--eval` (코드/수학/툴/NIAH) | **`4/4 QUALITY VERIFIED`** | **`4/4 QUALITY VERIFIED`** | `0 MB` swap · SHA-256 서명 |
| 4K 홀드아웃 PPL & FP32 KL (네이티브 `63.33 GiB` 대비) | **`5.165` · `0.0704` KL** | `5.247` · `0.0844` KL | FITQ+LDLQ가 **`-9.23 GiB`** 절감하며 더 높은 정밀도 |
| 공식 `effort=max` 추론 벤치 (`MMLU-Pro`/`AIME25`/`GPQA-D`) | **`85.0%` / `83.3%` / `72.0%`** | — | 완료 기준: `88.5%` / `100%` / `92.3%` (공식 참조 `83%`/`88%`/`81%`) |
| 코딩 디코드 (`oxil bench`, greedy / `temp=0.6`) | **`54.0` / `57.2 tok/s`** | **`50.4` / `50.4 tok/s`** (`61.1` off) | `Q2.5-FITQ`가 sampled에서 Q3보다 **`+13.5%`** 빠름 |
| 연속 배칭 `B=4` / `B=8` (멀티 에이전트) | **`81.3` / `83.9 tok/s`** | **`78.8` / `83.7 tok/s`** | `0 MB` swap (`SWARM B=3`: `69.8–70.3 tok/s`) |
| 콜드 로드 / `16K` 프리필 | `2.2 s` · **`205–222.8 tok/s`** | **`1.24 s`** (`14x`) · **`223.3 tok/s`** | Python MLX 대비 `7.9x` 빠름 |
| `128K` 장문 컨텍스트 (NIAH `2/2`, `bench --long`) | **`45.4–53.3 tok/s`** · **`349 ms`** T2 | **`53.2 tok/s`** (`+24%`) · **`348 ms`** T2 | Turn-2 지연 **`-41.6%`** 감소, `0 MB` swap |
| `268K` NVMe SSD (`M5S1`) & 중간 편집 (`HYPIC-M5`) | `34.9 ms` `M5S1` · `1.83x` `HYPIC` | **`21.5 s` SSD (`83x`)** · **`73.6 s` HYPIC** | NIAH `2/2`, `32.8–35.0 tok/s` |
| `524K` 실시간 NIAH (`524,194` tok, `2/2`) | **`23.1 tok/s`** (`130.7` prefill) | **`20.6 tok/s`** (`103.1` prefill) | `TQ4` KV **`1.85 GiB`**, `0 MB` swap |

> **팩 구성 및 Vision 안내**: `OXIL-Q2.5-FITQ-MTP` (`34.94 GiB`, 48 GB+ Mac) 및 `OXIL-Q3-MTP` (`44.17 GiB`, 64 GB+ Mac)는 텍스트·코딩·추론·툴 호출 전용입니다. 네이티브 30블록 Vision ViT가 필요한 96 GB+ Mac은 `oxil models pull mistral5-native` (`58.94 GiB`)를 사용하세요.

## Qwen4 35B, 범용 Metal 4 엔진 (`Glimmer 1.5`, `Qwen3-4B`) 및 네이티브 오디오/비디오

동일한 **M1 Max 64 GB (Direct Metal 4, `kv=tq4`, `0 MB` swap)** 기준:

| 모델 / 파이프라인 (`v0.2.0`, M1 Max 64 GB) | 디코드 / 프리필 속도 | 메모리 / 컨텍스트 | 품질 검증 및 비고 |
| :--- | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B`** (`4-bit` + `DFlash2`) | **`114.6–116.9 tok/s`** (`181` 피크, **`189.6`** `B=8`) | `1M` 라이브 (`41.4 GiB`) · `500K` SSD `3.3 s` | **`4/4 QUALITY VERIFIED`** · `128K` `68.2 tok/s` · `0.19 s` Esc |
| **`Meta Muse Glimmer 1.5 30B`** + `DFlash2` (범용 Metal 4) | **`31.6–36.7 tok/s`** (**`49.3`** `B=8`, `42.1` 툴) | `13.6 GiB` RAM · `26K`/`110K` NIAH `2/2` | **`4/4 QUALITY VERIFIED`** · `99.7%` `HotFork` · `libmlx` 미사용 |
| **`Qwen3-4B-4bit`** (범용 Metal 4, `< 24 GB` Mac) | **`70.6–73.4 tok/s`** (**`235.6`** `B=8`) · `313` prefill | `2.78 GiB` RAM · `2.07 s` 로드 · `106 ms` TTFT | **`4/4 QUALITY VERIFIED`** · `211 ms` Turn-2 · `libmlx` 미사용 |
| **`Cohere Transcribe 2.0 Nano`** (Metal 4 ASR) | **`0.48–1.42 s`** 지연 | **유휴 `0 MiB`** (`912 MB` 지연 로드) | **`0.00% WER`** (FLEURS EN/FR) · `video_url` & `input_audio` E2E |

## Mac 메모리 용량별 추천 매트릭스 (`oxil doctor` / `oxil setup`)

| Mac 통합 메모리 | 추천 Qwen4 / 범용 모델 | 추천 Mistral 5 95B | 메모리 전략 |
| :--- | :--- | :--- | :--- |
| **`8–18 GB`** | `oxil models pull qwen3-4b` (`2.8 GiB`) | — | 순수 Direct Metal 4 (`libmlx` 미사용, `71–73 tok/s`) |
| **`24 GB`** | `qwen4-oq2.5e` (`14.5 GiB`) 또는 `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` 자동 (`64K–128K`, 스왑 0) |
| **`32–36 GB`** | `swift-qwen4` (`21.3 GiB`) 또는 `glimmer-1.5` (`13.6 GiB`) | — | `PLE mmap` 자동 (`128K–1M`) |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | **`oxil models pull mistral5-q2.5`** (`34.94 GiB`) | FITQ+LDLQ `128K–524K` 스왑 0 |
| **`64 GB`** | `oxil models pull swift-qwen4` (`32.1 GiB`) | `mistral5-q2.5` (`34.9 GiB`) 또는 `mistral5-q3` (`44.2 GiB`) | Qwen4 `1M` / Mistral 5 `524K` 스왑 0 |
| **`96–512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` (`58.94 GiB`) | 풀 RAM 상주 + 30블록 Vision ViT |

## 에이전트 연동, GPU 양자화 CLI 및 Mac 리더보드

- **14+ 코딩 에이전트 및 데스크톱 앱 원클릭 연동** (네이티브 Anthropic `/v1/messages` + OpenAI `/v1/chat/completions`, `off / low / medium / high / xhigh / max` 추론 강도): **Claude Code** (`oxil launch claude`) · **GitHub Copilot CLI** (`oxil launch copilot`) · **OpenCode** (`oxil code .`) · **Aider** · **Cline** · **Kilo Code** · **OpenClaw** · **Hermes** · **OpenHands** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo / Continue** (`oxil launch editor`).
- **검증된 평가 및 리더보드 공유**: `oxil bench --eval --share`로 4개 품질 게이트를 검증하고 SHA-256 증명과 함께 [oxil.dev/leaderboard](https://oxil.dev/leaderboard)에 옵트인 제출할 수 있습니다(로컬 경로·개인정보 없음).
- **로컬 Metal 4 GPU 양자화기**: `oxil quantize <in> <out> --preset 48gb` (또는 `m5-q3-mixed`, `--dry-run` 지원).

---

- **전체 영문 문서 및 벤치마크 재현 스크립트**: [README.md (English)](../README.md) · [Direct Metal 3/4 엔진 아키텍처 노트](DIRECT_METAL_ENGINE.md)
- **공식 사이트 및 라이선스**: [https://oxil.dev](https://oxil.dev) · [Mac 리더보드](https://oxil.dev/leaderboard) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
