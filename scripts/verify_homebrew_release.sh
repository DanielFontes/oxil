#!/usr/bin/env bash
# Verifies that the published GitHub release tarball SHA-256 matches `zach0028/homebrew-oxil`
# and that `brew fetch --force` validates cleanly (prevents stale tap SHA incidents #42 / #57).
set -euo pipefail

VERSION="${1:-}"
if [ -z "$VERSION" ]; then
  echo "Usage: $0 <version>   (e.g. $0 0.2.10)" >&2
  exit 2
fi
VERSION="${VERSION#v}"
TAG="v${VERSION}"
ASSET="oxil-${TAG}-aarch64-apple-darwin.tar.gz"
URL="https://github.com/zach0028/oxil/releases/download/${TAG}/${ASSET}"

TMP_TAR="$(mktemp "/tmp/oxil-${VERSION}-XXXXXX.tar.gz")"
trap 'rm -f "$TMP_TAR"' EXIT

echo "==> Downloading release asset: $URL"
curl -fL --retry 3 --retry-delay 2 -o "$TMP_TAR" "$URL"
ACTUAL_SHA="$(shasum -a 256 "$TMP_TAR" | awk '{print $1}')"
echo "    Actual tarball SHA-256:  $ACTUAL_SHA"

FORMULA_CONTENT="$(gh api repos/zach0028/homebrew-oxil/contents/Formula/oxil.rb --jq '.content' | base64 -d)"
FORMULA_URL="$(printf '%s\n' "$FORMULA_CONTENT" | awk -F'"' '/url /{print $2; exit}')"
FORMULA_SHA="$(printf '%s\n' "$FORMULA_CONTENT" | awk -F'"' '/sha256 /{print $2; exit}')"
echo "    Formula URL:             $FORMULA_URL"
echo "    Formula SHA-256:         $FORMULA_SHA"

if [ "$FORMULA_URL" != "$URL" ]; then
  echo "FAIL: Formula URL mismatch (expected $URL, got $FORMULA_URL)" >&2
  exit 1
fi
if [ "$FORMULA_SHA" != "$ACTUAL_SHA" ]; then
  echo "FAIL: Formula SHA-256 mismatch (expected $ACTUAL_SHA, got $FORMULA_SHA)" >&2
  exit 1
fi

echo "==> Running brew update + brew fetch --force zach0028/oxil/oxil"
brew update >/dev/null
brew fetch --force zach0028/oxil/oxil
echo "PASS: Homebrew release $TAG verified end-to-end (SHA-256 exact match + brew fetch OK)."
