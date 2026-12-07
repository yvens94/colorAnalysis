from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from .labels import class_names, label_of


def read_annotations(cfg: dict) -> pd.DataFrame:
    root = Path(cfg["data"]["root"])
    # CSV has CRLF endings and quoted filenames containing commas; pandas handles both.
    return pd.read_csv(root / cfg["data"]["annotations"])


class ArmocromiaDataset(Dataset):
    def __init__(self, cfg: dict, partition: str, transform=None):
        df = read_annotations(cfg)
        self.df = df[df["partition"] == partition].reset_index(drop=True)
        self.root = Path(cfg["data"]["root"])
        self.column = cfg["data"]["image_column"]
        self.task = cfg["task"]
        self.classes = class_names(self.task)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.targets = [self.class_to_idx[label_of(r, self.task)] for _, r in self.df.iterrows()]
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.root / self.df.at[i, self.column]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.targets[i]
