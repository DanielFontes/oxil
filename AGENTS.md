# AGENTS.md — oxil Engineering Memory & Guardrails

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/adr/0001-adaptive-dual-drafter-dflash2-mtp.md](docs/adr/0001-adaptive-dual-drafter-dflash2-mtp.md) before modifying `oxil-backend`, `oxil-kv`, or `oxil-models`.

## Mandatory Quality Gate
Run before every commit:
```bash
make check
```
This enforces:
- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings` (`clippy::pedantic`, `unwrap_used`/`expect_used`/`panic` denied outside tests)
- `./scripts/check_line_limits.sh` (**recommended `<= 400` lines per source file; CI warns `> 400` and blocks `> 800` outside `tests/`**)
- `cargo test --workspace`

## Non-Negotiable Hardware & MLX Rules
1. **Memory safety (64 GB Apple Silicon)**: `Qwen4-35B-A3B` 4-bit weights occupy `~32.7–35.2 GB` unified RAM. NEVER run two 35B model processes concurrently on a 64 GB Mac; always benchmark sequentially.
2. **`gated_delta_update` fast path**: ALWAYS call `mx::fast::gated_delta_update` at native head counts (`Hv % 16 == 0`, e.g., `Hk=16, Hv=32`), then slice active heads afterwards (`Hv=14` hits a 35x–62x slower fallback kernel in `libmlx 0.32.5`).
3. **`gather_qmm` sorted shape**: `sorted_x` MUST be 3D `[N, 1, H]` with 1D `sorted_idx = [N]` (4D `[N, 1, 1, H]` broadcasts to `[N, N, 1, D]` and OOMs).
4. **Batch GPU syncs**: Use `MlxBackend::eval_batch()` (`EvalBatch`) instead of per-layer or per-tensor `eval` loops.
5. **`bfloat16` scalar casts**: Cast scalar constants (`0.0f`, `1e-6f`) to `input.dtype()` in C++ GDN/PLE ops to preserve bit-exactness with `mlx_vlm`.
6. **1-indexed `ple_layer_ids`**: Always locate PLE layers via `ple_layer_index()` (e.g., `ple_layer_ids = [2]` is `cache.layers[1]`), never hardcode index `0`.
7. **Pre-RoPE QSA invariant**: Never persist `pooled_index_keys` across edits; persist `raw_index_keys` and re-pool on stitch.
8. **Scientific rigor**: Every new optimization must be grounded in peer-reviewed/arXiv literature, tested against exact unoptimized execution (FP32 KL divergence + greedy parity), and fail closed on drift.
