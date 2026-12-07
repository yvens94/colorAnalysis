import logging
from pathlib import Path

import torch
from torch import nn

FARL_FILES = {
    "farl16": "FaRL-Base-Patch16-LAIONFace20M-ep16.pth",
    "farl64": "FaRL-Base-Patch16-LAIONFace20M-ep64.pth",
}


def _farl_visual(weights_path: Path) -> tuple[nn.Module, int]:
    """FaRL = OpenAI CLIP ViT-B/16 weights pre-trained on LAION-Face. Only the image tower is kept."""
    import open_clip

    if not weights_path.exists():
        raise FileNotFoundError(f"{weights_path} missing; run scripts/download_weights.sh")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    visual = {k.split("visual.", 1)[1]: v for k, v in state.items() if "visual." in k}
    # Drop FaRL's masked-image-modelling pre-training head; it is not part of the CLIP image encoder.
    visual = {k: v for k, v in visual.items()
              if not k.startswith(("mask_token", "lm_transformer.", "ln_lm.", "lm_head."))}

    # Build the empty architecture, then load FaRL into it. open_clip warns "initialized randomly"
    # because pretrained=None; that is expected here, so silence it and confirm the real load instead.
    clip_logger = logging.getLogger("open_clip")
    level = clip_logger.level
    clip_logger.setLevel(logging.ERROR)
    try:
        model = open_clip.create_model("ViT-B-16-quickgelu", pretrained=None)
    finally:
        clip_logger.setLevel(level)
    model.visual.load_state_dict(visual, strict=True)
    print(f"loaded FaRL weights from {weights_path.name} ({len(visual)} tensors)")
    return model.visual, model.visual.output_dim  # 512 (CLIP projected embedding)


def _resnext50() -> tuple[nn.Module, int]:
    from torchvision.models import ResNeXt50_32X4D_Weights, resnext50_32x4d

    m = resnext50_32x4d(weights=ResNeXt50_32X4D_Weights.IMAGENET1K_V1)
    dim = m.fc.in_features  # 2048
    m.fc = nn.Identity()
    return m, dim


def build_backbone(name: str, weights_dir: str | Path) -> tuple[nn.Module, int]:
    if name in FARL_FILES:
        return _farl_visual(Path(weights_dir) / FARL_FILES[name])
    if name == "resnext50":
        return _resnext50()
    raise ValueError(f"unknown backbone {name!r}")


class Head(nn.Module):
    """Paper classifier: FC(d -> d/2) -> ReLU -> Dropout(0.5) -> FC(d/2 -> classes)."""

    def __init__(self, in_dim: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(in_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class Classifier(nn.Module):
    """Frozen backbone + trainable head. Only head weights are saved in checkpoints."""

    def __init__(self, backbone: nn.Module, feat_dim: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.head = Head(feat_dim, num_classes, dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # keep BN stats / dropout of the frozen backbone fixed
        return self

    def forward(self, x):
        with torch.no_grad():
            feats = self.backbone(x).float()
        return self.head(feats)


def build_classifier(cfg: dict, num_classes: int) -> Classifier:
    backbone, dim = build_backbone(cfg["backbone"], cfg["weights_dir"])
    return Classifier(backbone, dim, num_classes, cfg["head"]["dropout"])
