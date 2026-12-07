"""Third-party fine-tuned checkpoints from the Hugging Face Hub (not by the paper authors).

menes000/armocromia-12-season-effnetv2s: tf_efficientnetv2_s fine-tuned end-to-end on 12 sub-types.
Input: RGB-M masked face, Resize(224, 224), ImageNet normalisation. Logits are returned in our
SUBTYPES order so the rest of the pipeline (metrics, Predictor) works unchanged.
"""

import torch
from torch import nn
from torchvision import transforms as T

from .labels import SUBTYPES
from .transforms import IMAGENET_MEAN, IMAGENET_STD

HF_REPO = "menes000/armocromia-12-season-effnetv2s"
HF_FILE = "armocromia_12season_effnetv2s.pth"

# Checkpoint class order (alphabetical English, ImageFolder style).
HF_CLASSES = [
    "autumn_deep", "autumn_soft", "autumn_warm",
    "spring_bright", "spring_light", "spring_warm",
    "summer_cool", "summer_light", "summer_soft",
    "winter_bright", "winter_cool", "winter_deep",
]
_EN_TO_IT = {"autumn": "autunno", "summer": "estate", "winter": "inverno", "spring": "primavera"}


def _to_ours(name: str) -> str:
    season, sub = name.split("_")
    return f"{_EN_TO_IT[season]}/{sub}"


class HFEffNetV2S(nn.Module):
    def __init__(self, state: dict):
        super().__init__()
        import timm

        # Checkpoint is a timm model whose `classifier` was replaced by this head (keys conv_stem.*, ..., classifier.*).
        self.net = timm.create_model("tf_efficientnetv2_s", pretrained=False)
        self.net.classifier = nn.Sequential(
            nn.Linear(self.net.num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, len(HF_CLASSES)),
        )
        self.net.load_state_dict(state)
        # Column i of our output = checkpoint column perm[i].
        self.register_buffer("perm", torch.tensor([HF_CLASSES.index(c) for c in
                                                   [next(h for h in HF_CLASSES if _to_ours(h) == s) for s in SUBTYPES]]))

    def forward(self, x):
        return self.net(x)[:, self.perm]


def load_hf_effnetv2s(cache_dir: str = "weights/hf") -> HFEffNetV2S:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HF_REPO, HF_FILE, local_dir=f"{cache_dir}/{HF_REPO.split('/')[1]}")
    return HFEffNetV2S(torch.load(path, map_location="cpu", weights_only=True)).eval()


def hf_transform() -> T.Compose:
    return T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
