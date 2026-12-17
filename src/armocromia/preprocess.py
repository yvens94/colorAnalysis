"""Turn an arbitrary photo into a Deep Armocromia style RGB-M image (paper Sec. 3.3, Fig. 1).

Facer detects the face and segments it into parts; hair, skin, brows, eyes, nose and mouth are
merged into one mask, everything else is blacked out, and the result is cropped to the mask.
"""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps

# LaPa labels: background, face, rb, lb, re, le, nose, ulip, imouth, llip, hair -> keep all but background.
DROP_LABELS = {"background"}
_PARSER_SIZE_MULTIPLE = 96
_MAX_IMAGE_SIDE = 768


def _resize_for_facer(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((_MAX_IMAGE_SIDE, _MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    width, height = image.size
    target_width = max(_PARSER_SIZE_MULTIPLE, ((width + _PARSER_SIZE_MULTIPLE - 1) // _PARSER_SIZE_MULTIPLE) * _PARSER_SIZE_MULTIPLE)
    target_height = max(_PARSER_SIZE_MULTIPLE, ((height + _PARSER_SIZE_MULTIPLE - 1) // _PARSER_SIZE_MULTIPLE) * _PARSER_SIZE_MULTIPLE)
    if (target_width, target_height) != image.size:
        left = (target_width - width) // 2
        top = (target_height - height) // 2
        image = ImageOps.expand(
            image,
            border=(left, top, target_width - width - left, target_height - height - top),
            fill=(0, 0, 0),
        )
    return image


class NoFaceError(RuntimeError):
    pass


@dataclass
class Preprocessed:
    masked: Image.Image   # RGB-M crop fed to the classifier
    mask: Image.Image     # binary mask of the same crop (L mode, 0/255)
    face_score: float


class FacePreprocessor:
    def __init__(self, device: str | torch.device = "cpu", parser: str = "farl/lapa/448",
                 detector: str = "retinaface/mobilenet", margin: float = 0.05):
        import facer

        self.facer = facer
        self.device = torch.device(device)
        self.detector = facer.face_detector(detector, device=self.device)
        self.parser = facer.face_parser(parser, device=self.device)
        self.margin = margin

    @torch.no_grad()
    def __call__(self, image: Image.Image) -> Preprocessed:
        image = _resize_for_facer(image)
        rgb = np.asarray(image.convert("RGB"))
        batch = self.facer.hwc2bchw(torch.from_numpy(rgb.copy())).to(self.device)

        faces = self.detector(batch)
        if len(faces["scores"]) == 0:
            raise NoFaceError("no face detected")
        # Keep only the largest face.
        rects = faces["rects"]
        areas = (rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1])
        i = int(areas.argmax())
        faces = {k: v[i:i + 1] for k, v in faces.items()}

        faces = self.parser(batch, faces)
        labels = faces["seg"]["logits"].argmax(dim=1)[0].cpu().numpy()
        keep = [j for j, n in enumerate(faces["seg"]["label_names"]) if n not in DROP_LABELS]
        mask = np.isin(labels, keep)
        if not mask.any():
            raise NoFaceError("face parsing produced an empty mask")

        ys, xs = np.nonzero(mask)
        h, w = mask.shape
        my, mx = int((ys.max() - ys.min()) * self.margin), int((xs.max() - xs.min()) * self.margin)
        y0, y1 = max(ys.min() - my, 0), min(ys.max() + my + 1, h)
        x0, x1 = max(xs.min() - mx, 0), min(xs.max() + mx + 1, w)

        crop_mask = mask[y0:y1, x0:x1]
        masked = rgb[y0:y1, x0:x1] * crop_mask[..., None]
        return Preprocessed(
            masked=Image.fromarray(masked.astype(np.uint8)),
            mask=Image.fromarray((crop_mask * 255).astype(np.uint8), mode="L"),
            face_score=float(faces["scores"][0]),
        )
