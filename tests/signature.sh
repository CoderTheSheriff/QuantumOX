#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-./src/quantumox}"
DEPTH="${2:-5}"

if [[ ! -x "$BIN" ]]; then
    echo "Error: executable not found: $BIN" >&2
    exit 1
fi

OUT=$("$BIN" bench "$DEPTH")
echo "$OUT" | tail -n 6

NODES=$(echo "$OUT" | awk -F':' '/Nodes searched/ {gsub(/ /, "", $2); print $2}')
if [[ -z "$NODES" || "$NODES" -le 0 ]]; then
    echo "Error: invalid bench node count: '$NODES'" >&2
    exit 1
fi

echo "Bench signature verified (depth=$DEPTH, nodes=$NODES)."
