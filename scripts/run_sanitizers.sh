#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${TMPDIR:-/tmp}/oxil-sanitizers"
mkdir -p "$OUT_DIR"

SRC="$ROOT_DIR/crates/oxil-metal/tests/cpp/test_control_plane_sanitizers.cpp"
INC="$ROOT_DIR/crates/oxil-metal/cpp"
COMMON_FLAGS=(-std=c++20 -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Werror -I"$INC")

MODE="${1:-all}"

run_asan() {
  echo "==> Building & running ASan + UBSan native control-plane suite"
  clang++ "${COMMON_FLAGS[@]}" -fsanitize=address,undefined -fno-sanitize-recover=all \
    "$SRC" -o "$OUT_DIR/control-plane-asan-ubsan"
  ASAN_OPTIONS="detect_leaks=0:abort_on_error=1:halt_on_error=1" \
    UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" \
    "$OUT_DIR/control-plane-asan-ubsan"
}

run_tsan() {
  echo "==> Building & running TSan native control-plane suite"
  clang++ "${COMMON_FLAGS[@]}" -fsanitize=thread \
    "$SRC" -o "$OUT_DIR/control-plane-tsan"
  TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
    "$OUT_DIR/control-plane-tsan"
}

case "$MODE" in
  asan|asan-ubsan)
    run_asan
    ;;
  tsan)
    run_tsan
    ;;
  all)
    run_asan
    run_tsan
    ;;
  *)
    echo "Usage: $0 [all|asan-ubsan|tsan]" >&2
    exit 2
    ;;
esac
