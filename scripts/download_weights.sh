#!/usr/bin/env bash
# Download the FaRL ViT-B/16 backbones (LAION-Face, 16 and 64 epochs) used by the paper.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p weights
base=https://github.com/FacePerceiver/FaRL/releases/download/pretrained_weights
for ep in 16 64; do
  f=FaRL-Base-Patch16-LAIONFace20M-ep$ep.pth
  [ -f "weights/$f" ] || curl -fL -o "weights/$f" "$base/$f"
done
ls -lh weights
