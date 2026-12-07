#!/usr/bin/env bash
# Reproduce paper Tables 2 and 3: 3 backbones x 2 tasks.
set -euo pipefail
cd "$(dirname "$0")/.."
for task in season subtype; do
  for backbone in farl16 farl64 resnext50; do
    uv run armocromia train --task "$task" --backbone "$backbone" "$@"
  done
done
