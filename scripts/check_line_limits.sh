#!/usr/bin/env bash
set -euo pipefail

WARN_LINES=400
MAX_LINES=800
WARNED=0
FAILED=0

while IFS= read -r -d '' file; do
    lines=$(wc -l < "$file" | tr -d ' ')
    if [ "$lines" -gt "$MAX_LINES" ]; then
        echo "FAIL: $file has $lines lines (hard cap: $MAX_LINES)" >&2
        FAILED=1
    elif [ "$lines" -gt "$WARN_LINES" ]; then
        echo "WARN: $file has $lines lines (recommended target: <= $WARN_LINES)" >&2
        WARNED=$((WARNED + 1))
    fi
done < <(
    find crates -type f \
        \( -name '*.rs' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.mm' -o -name '*.metal' \) \
        ! -path '*/tests/*' \
        -print0
)

if [ "$FAILED" -ne 0 ]; then
    exit 1
fi

if [ "$WARNED" -ne 0 ]; then
    echo "OK: all source files are within the ${MAX_LINES}-line hard cap (${WARNED} warning(s) above ${WARN_LINES})."
else
    echo "OK: all source files are within the ${WARN_LINES}-line target (hard cap: ${MAX_LINES})."
fi
