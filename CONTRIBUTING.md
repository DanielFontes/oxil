# Contributing to oxil

Thank you for your interest in contributing to `oxil`. This repository follows strict systems-engineering, clean-code, and clean-room standards so the engine remains fast, readable, and easy to audit.

## Prerequisites

- macOS on Apple Silicon (M1 / M2 / M3 / M4 / M5 / M6+)
- Rust toolchain (`1.88+`, with `rustfmt` and `clippy`)
- `libmlx` C++ library:

```bash
brew install mlx
```

If `libmlx` is installed in a custom location, export `MLX_DIR=/path/to/mlx` (containing `include/mlx/mlx.h` and `lib/libmlx.dylib`).

Optional (only for video decoding via `video_url`):

```bash
brew install ffmpeg
```

## Workspace Layout

```
crates/
├── oxil-backend   C++20 cxx bridge over libmlx + custom Metal kernels
├── oxil-kv        HYPIC-Qwen4 non-prefix KV engine, DriftGuard, NVMe SSD tier
├── oxil-models    Qwen4-35B-A3B text/vision loaders, tokenizer, M-RoPE, DFlash2/MTP
├── oxil-engine    Metal inference worker, HotSessionPool, MediaCache, Darwin RAM guard
├── oxil-server    Headless OpenAI (/v1/chat/completions) & Anthropic (/v1/messages) HTTP API
├── oxil-cli       Unified `oxil` CLI (daemon, `doctor`, `models`, `cache`, `ask`, `bench`, `config`, `launch`)
└── oxil-bench     Reproducible accuracy, roofline, and end-to-end benchmark harness
```

## Clean Code & CI Guardrails

Every pull request must pass `make check`:

```bash
make check
```

This enforces:
1. `cargo fmt --all -- --check`
2. `./scripts/check_line_limits.sh` (recommended `<= 400` lines per source file; CI warns above `400` and blocks above `800`, excluding `tests/`)
3. `cargo clippy --workspace --all-targets -- -D warnings` (safety + idiomatic lints, zero `unwrap()`, `expect()`, `panic!()`, `todo!()`, `dbg!()` in production code)
4. `cargo test --workspace` (all unit, Metal kernel parity, and tokenizer tests)

Additional guidelines:
- **Clean-room only**: Never copy source code from third-party inference engines. Implement algorithms from published papers and official model specifications.
- **No unverified performance claims**: Any kernel or scheduling optimization must include before/after numbers on real hardware and numerical parity checks (`rel_l2_diff` or exact token/KL parity).
- **Optional real-model parity tests**: Set `OXIL_TEST_MODEL_DIR` and/or `OXIL_TEST_HF_MODEL_DIR` to run full 248K-vocab tokenizer parity checks against local checkpoints.

## Adding a New Model Architecture

Core infrastructure is already decoupled from `Qwen4-35B-A3B` and can be reused directly:
- **`oxil-backend`**: C++20 `cxx` bridge to `libmlx`, fused Metal `MoE`, `GDN`, `QSA`/`Quest`, `TQ4` 4-bit KV, and GPU top-k logit pruning.
- **`oxil-kv`**: Content-addressed `HYPIC` chunk matcher, `DriftGuard`, and Blake3-verified NVMe SSD LRU tier.
- **`oxil-engine` & `oxil-server`**: 4-slot `HotSessionPool`, Darwin `phys_footprint` memory guard, off-worker media decode, OpenAI + Anthropic SSE & tool-calling APIs.

To add a new architecture (for example `Qwen3-MoE`, `Llama`, or `DeepSeek` MLA):
1. Add its `config.json` variant to `ModelArchitecture` in `crates/oxil-models/src/config.rs`.
2. Add a model module under `crates/oxil-models/src/<arch>/` reusing `weights.rs`, `tokenizer_hf.rs`, `cache_tq4.rs`, and `oxil-backend` kernels.
3. Wire model dispatch in `crates/oxil-engine/src/runtime.rs` and `crates/oxil-server/src/main.rs` (`resolve_checkpoint_dir`).
4. Include parity tests against an unquantized reference (`KL` / greedy token match) and hardware benchmarks in the PR.

## Submitting a Pull Request

1. Fork the repository and create a focused branch (`feat/...`, `fix/...`, `perf/...`).
2. Keep commits small, self-contained, and verified with `make check`.
3. Include hardware specs, model checkpoint name, and measured metrics in the PR description for performance changes.
