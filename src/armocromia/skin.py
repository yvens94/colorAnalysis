"""Skin-only colour measurement: Facer LaPa 'face' pixels -> median CIELAB and ITA.

The dataset masks merge hair, eyes and lips with skin; this isolates skin so the light/deep
signal can be compared across photos (e.g. to reject synthetic edits that drift in colour).
ITA (Individual Typology Angle) = atan((L* - 50) / b*); lower = deeper skin.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.ndimage import binary_erosion

from .color_features import srgb_to_lab
from .preprocess import NoFaceError, _resize_for_facer


@dataclass
class SkinTone:
    L: float
    a: float
    b: float
    n_pixels: int
    hair_L: float | None = None   # median hair L* (None when too little hair is visible)

    @property
    def ita(self) -> float:
        return math.degrees(math.atan2(self.L - 50, self.b))


class SkinMeter:
    def __init__(self, device: str | torch.device = "cpu", parser: str = "farl/lapa/448",
                 detector: str = "retinaface/mobilenet", erode: int = 3):
        import facer

        self.facer = facer
        self.device = torch.device(device)
        self.detector = facer.face_detector(detector, device=self.device)
        self.parser = facer.face_parser(parser, device=self.device)
        self.erode = erode

    @torch.no_grad()
    def __call__(self, image: Image.Image) -> SkinTone:
        rgb = np.asarray(_resize_for_facer(ImageOps.exif_transpose(image)))
        batch = self.facer.hwc2bchw(torch.from_numpy(rgb.copy())).to(self.device)
        faces = self.detector(batch)
        if len(faces["scores"]) == 0:
            raise NoFaceError("no face detected")
        rects = faces["rects"]
        i = int(((rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1])).argmax())
        faces = self.parser(batch, {k: v[i:i + 1] for k, v in faces.items()})
        labels = faces["seg"]["logits"].argmax(dim=1)[0].cpu().numpy()
        skin = binary_erosion(labels == faces["seg"]["label_names"].index("face"), iterations=self.erode)
        if skin.sum() < 200:
            raise NoFaceError("too few skin pixels")
        lab = srgb_to_lab(rgb)
        L, a, b = np.median(lab[skin], axis=0)
        hair = binary_erosion(labels == faces["seg"]["label_names"].index("hair"), iterations=self.erode)
        hair_L = float(np.median(lab[hair][:, 0])) if hair.sum() >= 200 else None
        return SkinTone(float(L), float(a), float(b), int(skin.sum()), hair_L)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Inverse of color_features.srgb_to_lab: CIELAB (D65) (..., 3) -> sRGB uint8, clipped."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    f = np.stack([fy + a / 500, fy, fy - b / 200], axis=-1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29))
    xyz = xyz * np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    m = np.array([[3.2404542, -1.5371385, -0.4985314],
                  [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]], dtype=np.float32)
    c = np.clip(xyz @ m.T, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)


def match_skin(image: Image.Image, target: SkinTone, meter: "SkinMeter", iterations: int = 3,
               tol: float = 0.5) -> tuple[Image.Image, SkinTone]:
    """Shift the whole image in CIELAB until its median skin colour matches `target`.

    For edits that only change shape (eyes, lips, hair length), this undoes the generator's
    global colour cast. Iterates because sRGB clipping can leave a residual.
    """
    lab = srgb_to_lab(np.asarray(image.convert("RGB")))
    offset = np.zeros(3, dtype=np.float32)
    tone = meter(image)
    for _ in range(iterations):
        delta = np.array([target.L - tone.L, target.a - tone.a, target.b - tone.b], dtype=np.float32)
        if np.abs(delta).max() <= tol:
            break
        offset += delta
        image = Image.fromarray(lab_to_srgb(lab + offset))
        tone = meter(image)
    return image, tone
