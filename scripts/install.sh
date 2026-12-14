#!/bin/sh
# One-line installer for prebuilt OXIL macOS arm64 (Apple Silicon) binaries.
# Usage: curl -fsSL https://raw.githubusercontent.com/zach0028/oxil/main/scripts/install.sh | sh
set -eu

REPO="zach0028/oxil"
INSTALL_DIR="${OXIL_INSTALL_DIR:-$HOME/.local/bin}"

say() { printf '%s\n' "$*"; }
die() { printf 'oxil install error: %s\n' "$*" >&2; exit 1; }

OS="$(uname -s)"
ARCH="$(uname -m)"
[ "$OS" = "Darwin" ] || die "OXIL requires macOS on Apple Silicon (detected: ${OS} ${ARCH})."
[ "$ARCH" = "arm64" ] || die "OXIL requires Apple Silicon arm64 (detected: ${ARCH})."

# Ensure Apple MLX C++ library is present (linked dynamically by oxil-server).
has_libmlx() {
  [ -f "/opt/homebrew/opt/mlx/lib/libmlx.dylib" ] \
    || [ -f "/opt/homebrew/lib/libmlx.dylib" ] \
    || [ -f "/usr/local/opt/mlx/lib/libmlx.dylib" ]
}

if ! has_libmlx; then
  if command -v brew >/dev/null 2>&1; then
    say "Installing Apple MLX library via Homebrew (brew install mlx)..."
    brew install mlx
  else
    die "libmlx.dylib not found and Homebrew is not installed. Install Homebrew (https://brew.sh) then run: brew install mlx"
  fi
fi

# Resolve release tag without hitting unauthenticated GitHub API rate limits.
if [ -n "${OXIL_VERSION:-}" ]; then
  TAG="$OXIL_VERSION"
else
  FINAL_URL="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest")" \
    || die "could not resolve latest release tag from GitHub"
  TAG="${FINAL_URL##*/}"
  [ -n "$TAG" ] && [ "$TAG" != "latest" ] || die "no published release found at https://github.com/${REPO}/releases"
fi

ARCHIVE="oxil-${TAG}-macos-arm64.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

say "Downloading oxil ${TAG} (macos-arm64)..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}" \
  || die "failed to download ${BASE_URL}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/${ARCHIVE}.sha256" -o "${TMP_DIR}/${ARCHIVE}.sha256" \
  || die "failed to download ${BASE_URL}/${ARCHIVE}.sha256"

say "Verifying SHA-256 checksum..."
(cd "$TMP_DIR" && shasum -a 256 -c "${ARCHIVE}.sha256") \
  || die "SHA-256 verification failed for ${ARCHIVE}"

tar -C "$TMP_DIR" -xzf "${TMP_DIR}/${ARCHIVE}"
EXTRACTED="${TMP_DIR}/oxil-${TAG}-macos-arm64"
[ -f "${EXTRACTED}/oxil" ] && [ -f "${EXTRACTED}/oxil-server" ] \
  || die "unexpected archive layout inside ${ARCHIVE}"

mkdir -p "$INSTALL_DIR"
install -m 0755 "${EXTRACTED}/oxil" "${INSTALL_DIR}/oxil"
install -m 0755 "${EXTRACTED}/oxil-server" "${INSTALL_DIR}/oxil-server"

say ""
say "Installed $("${INSTALL_DIR}/oxil" --version) to ${INSTALL_DIR}"

if ! MLX_OUT="$("${INSTALL_DIR}/oxil-server" --check-mlx 2>&1)"; then
  case "$MLX_OUT" in
    *"unexpected argument"*) ;;
    *)
      say ""
      say "Warning: libmlx C++ ABI mismatch detected:"
      say "$MLX_OUT"
      ;;
  esac
fi

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    say ""
    say "Add ${INSTALL_DIR} to your PATH:"
    say "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

say ""
say "Next steps:"
say "  oxil doctor"
say "  oxil models pull swift-qwen4 && oxil models pull dflash2   # or: oxil models pull qwen4"
say "  oxil start && oxil bench --markdown"
