#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [ -e fused ]; then
  echo "Rename the existing fused directory before running again." >&2
  exit 2
fi
BASE="$(python exact_base.py)"
mlx_lm.fuse --model "$BASE" --adapter-path "$PWD/model" --save-path "$PWD/fused"
echo "Standalone MLX model: $PWD/fused"
