[English](../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | **한국어** | [Français](README.fr.md) | [Deutsch](README.de.md) | [Español](README.es.md) | [Português](README.pt-BR.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/oxil-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/oxil-banner-light.svg" />
    <img alt="OXIL - Apple Silicon용 로우레벨 로컬 LLM 및 VLM 추론 엔진" src="assets/oxil-banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <strong>OXIL v0.1.9: Apple Silicon(M1~M6)의 한계를 끌어내는 Rust + Direct Metal 4 로컬 LLM·VLM 추론 엔진.</strong><br />
  Python 불필요 · 단일 네이티브 바이너리 · Apache-2.0 · <a href="https://oxil.dev">oxil.dev</a> · <a href="../README.md">영문 전체 README</a>
</p>

---

## 왜 OXIL인가

24 GB~512 GB 통합 메모리 Mac에서 장문 컨텍스트 코딩 에이전트(`Claude Code`, `OpenCode`, `Aider`, `Cline` 등)를 로컬로 돌리면 세 가지 장벽에 부딪힙니다. 비양자화 KV 캐시로 인한 macOS 스왑 폭주, 파일 중간 수정이나 서버 재시작 시 수십만 토큰을 다시 프리필해야 하는 대기 시간, 그리고 범용 그래프 디스패치의 오버헤드입니다.

OXIL은 Rust와 직접 작성한 Direct Metal 4 셰이더로 이 문제를 근본적으로 해결합니다. M1~M6 전 기종에서 Metal 4 명령 큐와 상주 리지던시 셋을 기본 활성화하고, `TQ4` 4-bit KV 캐시, `HotSessionPool`, `HYPIC` 중간 편집 스티칭, `NVMe SSD` 콜드 복구를 결합해 64 GB Mac에서도 524K~1M 컨텍스트를 스왑 없이 실전 속도로 실행합니다.

## 3줄 빠른 시작

```bash
brew install zach0028/oxil/oxil
oxil models pull mistral5-q3   # Qwen4 사용 시: oxil models pull swift-qwen4
oxil launch claude             # 또는: oxil code .  |  oxil bench --long
```

> `oxil models pull`은 다운로드 직후 체크포인트를 자동 활성화합니다(Qwen4 다운로드 시 `DFlash2` 드래프터 자동 포함). `oxil launch`와 `oxil code`는 백그라운드 `oxil-server` 구동과 에이전트 연결을 한 번에 처리합니다.

## Mistral 5 Nano (95B-A7B, 순수 Direct Metal 4) 실측 벤치마크

**2021 Apple M1 Max 64 GB (macOS 27, `libmlx` 미사용, 내장 `MTP depth=3`, `kv=tq4`)**에서 [`oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP`](https://huggingface.co/oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP)(`44.17 GiB`)를 측정한 결과입니다:

| 벤치마크 항목 (M1 Max 64 GB, 순수 Direct Metal 4) | 실측 결과 | 비교 / 메모리 |
| :--- | :---: | :--- |
| 단일 스트림 디코드 `B=1` (`thinking=off`) | **`61.1 tok/s`** | TTFT `310 ms`, 불필요한 thinking 토큰 0 |
| 단일 스트림 디코드 `B=1` (`thinking=on`, `MTP depth=3`) | **`42.2 - 52.3 tok/s`** | 내장 `MTP` 무손실 투기적 디코딩 |
| 연속 배칭 `B=8` (멀티 에이전트 동시 실행) | **`83.7 tok/s`** | `0 MB` swap (`B=4`: `78.8 tok/s`) |
| 콜드 로드 시간 (제로카피 `mmap`) | **`1.24 s`** | Python MLX 대비 **`14x`** 빠름 |
| `16K` 콜드 프리필 (`T=512` 그룹 MMA) | **`223.3 tok/s`** | Python MLX 대비 **`7.9x`** 빠름 |
| `128K` 장문 컨텍스트 (`131,211` tok, NIAH `2/2`) | **`43.0 tok/s`** | Turn-2 핫 세션 **`596 ms`**, `860 MiB` KV, `0 MB` swap |
| `268K` NVMe SSD 콜드 재시작 복구 (`M5S1`) | **`21.5 s` TTFT** | 콜드 대비 **`83x`** 빠름, `32.8 tok/s`, NIAH `2/2` |
| `268K` 중간 코드 편집 스티칭 (`HYPIC-M5`) | **`73.6 s` TTFT** | 콜드 대비 **`24.4x`** 빠름, `221,760` tok GPU 스티칭, `35.0 tok/s` |
| `524K` 실시간 NIAH (`524,194` tok, `2/2` 통과) | **`20.6 tok/s`** | `TQ4` KV 단 **`1.85 GiB`**, `0 MB` swap |
| 네이티브 `MXFP4` 대비 수치 오차 | **`KL = 3.22e-7`** | `top-1` 정확 일치 |

> **팩 구성 및 Vision 안내**: `OXIL-Q3-MTP`(`44.17 GiB`, 64 GB Mac용)는 텍스트·코딩·추론(`[THINK]`)·툴 호출(`[TOOL_CALLS]`) 전용으로 설계되어 장문 컨텍스트 여유 메모리를 확보하기 위해 `3.11 GiB` 규모의 30블록 Vision ViT 가중치를 제외했습니다. 네이티브 Vision이 필요한 96 GB 이상 Mac에서는 `oxil models pull mistral5-native`(공식 `58.94 GiB` `MXFP4+FP8+ViT`)를 사용하세요. 36~48 GB Mac용 2-bit / 2.5-bit `FITQ` 트렐리스 팩도 [huggingface.co/oxil-engine](https://huggingface.co/oxil-engine)에 곧 공개됩니다.

## Qwen4 35B-A3B (M1~M6 기본 Direct Metal 4) 실측 벤치마크

동일한 **M1 Max 64 GB (`Swift-Qwen4-35B-A3B-MLX-4bit` + `DFlash2` + `TQ4`)** 기준 실측치입니다:

| 벤치마크 항목 (M1 Max 64 GB, Direct Metal 4) | 실측 결과 | 비고 |
| :--- | :---: | :--- |
| 코딩 Greedy 디코드 (`oxil bench`) | **`111.3 tok/s`** | `v0.1.7` 대비 **`+45%`** 향상 |
| 단독 피크 디코드 속도 | **`181.0 tok/s`** | Direct Metal 4 `L<=16` 무손실 투기적 디코딩 |
| 연속 배칭 `B=8` 합산 처리량 | **`187.5 tok/s`** | `33.3 GiB` RAM, `0 MB` swap |
| Apple10 M5 NAX 통합 커널 | **`22`개 NAX 커널** | `4 / 6 / 8-bit` 어파인 양자화 전면 지원 |
| `500K` NVMe SSD 콜드 복구 | **`3.3 s`** | 콜드 대비 **`307x`** 빠름 |
| `~1M` (`986.4K`) NVMe SSD 콜드 복구 | **`24.1 s`** | 콜드 대비 **`84x`** 빠름, `43.2 GB` RAM 실시간 구동 |
| `987K` 컨텍스트 `Esc` 취소 되감기 | **`0.19 s`** | KV 복사 0 체크포인트 롤백, `2/2` 정확 회수 |

## Mac 메모리 용량별 추천 매트릭스

`oxil doctor` 또는 `oxil setup`을 실행하면 칩과 통합 메모리를 자동 감지해 최적 조합을 제안합니다:

| Mac 통합 메모리 | 추천 Qwen4 35B 프리셋 | 추천 Mistral 5 95B 프리셋 | 메모리 전략 |
| :--- | :--- | :--- | :--- |
| **`24 GB`** | `oxil models pull qwen4-oq2.5e` | *(경량 모델 추후 지원)* | `PLE mmap` 자동 (`~14.5 GiB` 부팅, `64K-128K`) |
| **`32-36 GB`** | `swift-qwen4` / `qwen4-oq3e` | *`FITQ t2` 출시 예정* | `PLE mmap` 자동 (`17.3-21.3 GiB`, `128K-1M`) |
| **`48 GB`** | `swift-qwen4` / `swift-qwen4-6bit` | *`FITQ t2.5` 출시 예정* | `PLE mmap` (`21.3-30 GiB`, `500K-1M`) |
| **`64 GB`** | `oxil models pull swift-qwen4` | `oxil models pull mistral5-q3` | Qwen4 `32.1 GiB` RAM 상주 / Mistral 5 `44.17 GiB` 스왑 0 |
| **`96-512 GB`** | `oxil models pull swift-qwen4-8bit` | `oxil models pull mistral5-native` | 풀 RAM 상주, Mistral 5 30블록 Vision ViT 포함 (`58.94 GiB`) |

## 14개 코딩 에이전트 및 데스크톱 앱 원클릭 연동

네이티브 **Anthropic `/v1/messages`**(`count_tokens`, `thinking`, `tool_use`)와 **OpenAI `/v1/chat/completions`**를 모두 지원하며, `off / low / medium / high / xhigh / max` 추론 강도 제어를 완벽히 노출합니다:

- **CLI 코딩 에이전트**: **Claude Code** (`oxil launch claude`) · **OpenCode** (`oxil code .`) · **Aider** (`oxil launch aider`) · **Cline** (`oxil launch cline`) · **Kilo Code** (`oxil launch kilo`) · **OpenClaw** (`oxil launch openclaw`) · **Hermes Agent** (`oxil launch hermes`) · **OpenHands** (`oxil launch openhands`)
- **데스크톱 앱·웹 UI·에디터**: **OpenCode Desktop** · **OpenWork** · **Open WebUI** · **Cherry Studio** · **Msty** · **VS Code Copilot / Zed / Roo Code / Continue** (`oxil launch editor`)

---

- **전체 영문 문서 및 벤치마크 재현 스크립트**: [README.md (English)](../README.md) · [Direct Metal 3/4 엔진 아키텍처 노트](DIRECT_METAL_ENGINE.md)
- **공식 사이트 및 라이선스**: [https://oxil.dev](https://oxil.dev) · [Hugging Face (`oxil-engine`)](https://huggingface.co/oxil-engine) · Apache-2.0
