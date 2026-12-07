"""Hand-crafted CIELAB statistics of the masked face region (hair + skin + eyes + brows + lips).

Armocromia "value" (light vs deep) is about how dark hair, eyes and skin are and how much they
contrast, which L* measures directly. The merged dataset mask does not separate parts, so the
lightness distribution is summarised with percentiles: dark percentiles ~ hair/eyes/brows,
bright percentiles ~ skin.
"""

import numpy as np
from PIL import Image

L_PERCENTILES = (5, 10, 25, 50, 75, 90, 95)

FEATURE_NAMES = (
    [f"L_p{p}" for p in L_PERCENTILES]
    + ["L_mean", "L_std", "L_contrast_p90_p10", "frac_L_lt_25", "frac_L_lt_40", "frac_L_gt_70"]
    + ["a_mean", "a_std", "b_mean", "b_std", "chroma_mean", "chroma_p90", "hue_mean_deg"]
    + ["bright_a_mean", "bright_b_mean", "bright_chroma_mean"]   # brightest half ~ skin undertone
)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB uint8 (..., 3) -> CIELAB (D65), float32 (..., 3)."""
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_features(image: Image.Image, mask: Image.Image, size: int = 256) -> np.ndarray:
    image = image.convert("RGB").resize((size, size), Image.BILINEAR)
    mask = mask.convert("L").resize((size, size), Image.NEAREST)
    keep = np.asarray(mask) > 127
    lab = srgb_to_lab(np.asarray(image))[keep]
    if len(lab) < 50:
        return np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32)
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    chroma = np.hypot(a, b)
    pct = np.percentile(L, L_PERCENTILES)
    bright = L >= np.median(L)
    feats = [
        *pct, L.mean(), L.std(), pct[5] - pct[1], (L < 25).mean(), (L < 40).mean(), (L > 70).mean(),
        a.mean(), a.std(), b.mean(), b.std(), chroma.mean(), np.percentile(chroma, 90),
        np.degrees(np.arctan2(b.mean(), a.mean())),
        a[bright].mean(), b[bright].mean(), chroma[bright].mean(),
    ]
    return np.asarray(feats, dtype=np.float32)
