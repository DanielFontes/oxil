## Summary
- What does this PR change and why?

## Hardware & Checkpoint Tested
- **Mac**: e.g., Apple M1 Max 64 GB, macOS 15.x, `libmlx 0.32.5`
- **Checkpoint**: e.g., `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` (+ optional `DFlash2`)

## Verification Checklist
- [ ] `make check` passes (`cargo fmt --check`, `./scripts/check_line_limits.sh`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`)
- [ ] Every modified/added `.rs`, `.cpp`, `.hpp`, and `.metal` file is `<= 400` lines
- [ ] Clean-room implementation (no code copied from third-party inference engines)
- [ ] For kernel / scheduling / cache changes: numerical parity (`rel_l2_diff` or exact token / KLD parity) and before/after measurements are included below

## Before / After Measurements (if applicable)
| Metric | Before | After | Parity / KLD |
|---|---:|---:|---|
| | | | |
