"""Add accepted synthetic variations to a copy of the Deep Armocromia annotations as train rows.

Each accepted image (generate_variations.py output) goes through the same Facer preprocessing as
the dataset (RGB-M crop + binary mask), saved next to the synthetic images. The new annotations
file lives in the dataset root with paths relative to it, so a config only needs
`data.annotations` changed. The original 20 photos are never added; only their variations.

    uv run python scripts/add_synthetic_to_annotations.py coloranalysisdata/synthetic/black_models
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from armocromia.preprocess import FacePreprocessor, NoFaceError


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("synthetic", type=Path, help="generate_variations.py output dir")
    ap.add_argument("--root", type=Path, default=Path("coloranalysisdata/data/release"))
    ap.add_argument("--base", default="annotations.csv")
    ap.add_argument("--out", default="annotations_plus_synthetic.csv")
    a = ap.parse_args()

    man = pd.read_csv(a.synthetic / "manifest.csv").drop_duplicates("file", keep="last")
    man = man[man.status == "accepted"]
    (a.synthetic / "RGB-M").mkdir(exist_ok=True)
    (a.synthetic / "BM").mkdir(exist_ok=True)
    pre = FacePreprocessor("cpu")
    rel = lambda p: os.path.relpath(p, a.root)  # noqa: E731
    rows = []
    for r in man.itertuples():
        src = a.synthetic / "accepted" / r.file
        masked, mask = a.synthetic / "RGB-M" / r.file, a.synthetic / "BM" / r.file
        if not masked.exists():
            try:
                out = pre(ImageOps.exif_transpose(Image.open(src)))
            except NoFaceError as e:
                print(f"skip {r.file}: {e}")
                continue
            out.masked.save(masked)
            out.mask.save(mask)
        season, sub = r.subtype.split("/")
        rows.append({"class": season, "sub_class": sub, "partition": "train", "celeba": False,
                     "path_rgb_original": rel(src), "path_rgb_masked": rel(masked), "path_mask": rel(mask)})

    base = pd.read_csv(a.root / a.base)
    extra = pd.DataFrame(rows)
    pd.concat([base, extra], ignore_index=True).to_csv(a.root / a.out, index=False)
    print(f"{len(extra)} synthetic train rows added -> {a.root / a.out}")
    print(extra.groupby("class").size().to_dict())


if __name__ == "__main__":
    main()
