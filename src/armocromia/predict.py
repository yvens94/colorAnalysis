"""Inference: photo -> Facer preprocessing -> frozen backbone + trained head -> season / sub-type."""

from pathlib import Path

import torch
from PIL import Image

from .device import get_device
from .labels import TEMPERATURE, VALUE, display, season_from, season_of
from .models import build_classifier
from .transforms import eval_transform


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str | None = None, preprocess: bool = True,
                 weights_dir: str | None = None):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.cfg = ckpt["config"]
        if weights_dir:
            self.cfg["weights_dir"] = weights_dir
        self.classes = ckpt["classes"]
        self.device = get_device(device)

        self.model = build_classifier(self.cfg, len(self.classes))
        self.model.head.load_state_dict(ckpt["head"])
        self.model.to(self.device).eval()
        self.transform = eval_transform(self.cfg)

        self.preprocessor = None
        if preprocess:
            from .preprocess import FacePreprocessor
            preprocess_device = "cpu" if self.device.type == "mps" else self.device
            self.preprocessor = FacePreprocessor(preprocess_device)

    @torch.no_grad()
    def __call__(self, image: Image.Image, top_k: int = 3, temperature: str | None = None) -> dict:
        """`image` is a raw photo, or an already-masked RGB-M image if preprocess=False.

        `temperature` ("warm" = gold suits, "cool" = silver suits) is the user's own answer; with a
        `value` or `season` model it narrows the result to the two matching seasons.
        """
        if self.preprocessor is not None:
            image = self.preprocessor(image).masked
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = self.model(x).softmax(dim=1)[0].cpu()

        ranked = sorted(zip(self.classes, probs.tolist()), key=lambda t: -t[1])
        out = {"top": [{"label": c, "name": display(c), "prob": p} for c, p in ranked[:top_k]]}
        if self.cfg["task"] == "subtype":
            # Season = sum of its three sub-type probabilities.
            seasons: dict[str, float] = {}
            for c, p in ranked:
                seasons[season_of(c)] = seasons.get(season_of(c), 0.0) + p
            out["season"] = sorted(({"label": s, "name": display(s), "prob": p} for s, p in seasons.items()),
                                   key=lambda d: -d["prob"])
        if temperature is not None:
            if self.cfg["task"] == "value":
                value_probs = dict(zip(self.classes, probs.tolist()))
            elif self.cfg["task"] == "season":
                value_probs = {}
                for c, p in zip(self.classes, probs.tolist()):
                    if TEMPERATURE[c] == temperature:
                        value_probs[VALUE[c]] = p
                total = sum(value_probs.values())
                value_probs = {v: p / total for v, p in value_probs.items()}
            else:
                raise ValueError("temperature is supported for value and season models")
            out["season_given_temperature"] = sorted(
                ({"label": season_from(temperature, v), "name": display(season_from(temperature, v)), "prob": p}
                 for v, p in value_probs.items()), key=lambda d: -d["prob"])
        return out
