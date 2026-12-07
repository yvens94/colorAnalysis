"""Cached per-image features: frozen-backbone embeddings and CIELAB color statistics.

Frozen backbones give the same embedding every time for un-augmented images, so computing them once
turns head experiments into seconds instead of a 50-epoch run.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .color_features import lab_features
from .data import ArmocromiaDataset, read_annotations
from .device import get_device
from .models import build_backbone
from .train import make_loader
from .transforms import eval_transform

CACHE_DIR = Path("runs/cache")


def backbone_embeddings(cfg: dict, partition: str, device: str | None = None) -> np.ndarray:
    path = CACHE_DIR / f"{cfg['backbone']}_{cfg['data']['image_column']}_{partition}.npy"
    if path.exists():
        return np.load(path)
    dev = get_device(device)
    backbone, _ = build_backbone(cfg["backbone"], cfg["weights_dir"])
    backbone = backbone.eval().to(dev)
    ds = ArmocromiaDataset(cfg, partition, eval_transform(cfg))
    feats = []
    with torch.no_grad():
        for x, _ in tqdm(make_loader(ds, cfg, False), desc=f"{cfg['backbone']} {partition}", leave=False):
            feats.append(backbone(x.to(dev)).float().cpu())
    out = torch.cat(feats).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def color_features(cfg: dict, partition: str) -> np.ndarray:
    path = CACHE_DIR / f"lab_{partition}.npy"
    if path.exists():
        return np.load(path)
    df = read_annotations(cfg)
    df = df[df["partition"] == partition]
    root = Path(cfg["data"]["root"])
    out = np.stack([
        lab_features(Image.open(root / r["path_rgb_masked"]), Image.open(root / r["path_mask"]))
        for _, r in tqdm(df.iterrows(), total=len(df), desc=f"LAB {partition}", leave=False)
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out
