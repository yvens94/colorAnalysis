"""Does retraining the season head fix light-season errors on darker skin? Leave-one-person-out.

Four head variants, trained on cached frozen-FaRL embeddings (no augmentation, so each run takes
seconds), each scored on the 20 labelled Black-model photos with that person held out entirely:

  1. base      Deep Armocromia train only (reference; should land near the deployed model)
  2. weighted  + extra loss weight on light-season (Spring/Summer) train images with deeper skin
  3. synth     + accepted synthetic variations of the *other* 19 people
  4. both      2 + 3

--task value trains a light/deep head instead; the user's true warm/cool then turns light/deep
into a season (the app's "season with your temperature input"), so only that mode is scored.

With --task season, each person is scored two ways: "free" (argmax over 4 seasons) and "given temperature" (the
user supplies warm/cool, as the app allows, so only light vs deep is decided). Also reports
Deep Armocromia test accuracy, so a fix that costs the main dataset is visible.

    uv run python scripts/eval_black_models.py \
        --people "~/Desktop/Color Analysis Training for Black People" \
        --synthetic coloranalysisdata/synthetic/black_models --skin runs/cache/skin_tone.csv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from generate_variations import IMAGE_SUFFIXES, load_rgb, parse_source  # noqa: E402

from armocromia.config import load_config
from armocromia.data import read_annotations
from armocromia.device import get_device
from armocromia.embeddings import CACHE_DIR, backbone_embeddings
from armocromia.labels import SEASONS, TEMPERATURE, VALUE, class_names, season_of
from armocromia.models import Head, build_backbone
from armocromia.preprocess import FacePreprocessor
from armocromia.transforms import eval_transform


def embed_photos(paths: list[Path], cfg: dict, cache: Path, device) -> np.ndarray:
    """Raw photos -> Facer RGB-M crop -> frozen backbone embedding (cached by file list)."""
    key = [str(p) for p in paths]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == key:
            return z["emb"]
    pre = FacePreprocessor("cpu")
    backbone, _ = build_backbone(cfg["backbone"], cfg["weights_dir"])
    backbone = backbone.eval().to(device)
    tf = eval_transform(cfg)
    out = []
    with torch.no_grad():
        for p in paths:
            x = tf(pre(load_rgb(p)).masked).unsqueeze(0).to(device)
            out.append(backbone(x).float().cpu().numpy()[0])
    emb = np.stack(out)
    np.savez(cache, paths=np.array(key), emb=emb)
    return emb


def train_head(X, y, w, cfg, seed: int, n_classes: int) -> Head:
    """Same head, optimiser and schedule as armocromia.train, on cached embeddings; last epoch."""
    torch.manual_seed(seed)
    t = cfg["train"]
    head = Head(X.shape[1], n_classes, cfg["head"]["dropout"])
    opt = torch.optim.AdamW(head.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, **t["scheduler"])
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    X, y, w = torch.as_tensor(X), torch.as_tensor(y), torch.as_tensor(w, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for _ in range(t["epochs"]):
        head.train()
        for idx in torch.randperm(len(y), generator=g).split(t["batch_size"]):
            loss = (loss_fn(head(X[idx]), y[idx]) * w[idx]).sum() / w[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return head.eval()


@torch.no_grad()
def predict(head: Head, X) -> np.ndarray:
    return head(torch.as_tensor(X)).softmax(1).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--people", type=Path, required=True, help="folder of labelled original photos")
    ap.add_argument("--synthetic", type=Path, required=True, help="generate_variations.py output dir")
    ap.add_argument("--skin", type=Path, required=True, help="per-image skin ITA for the dataset (csv)")
    ap.add_argument("--task", choices=["season", "value"], default="season")
    ap.add_argument("--checkpoint", type=Path, help="deployed checkpoint for the reference row "
                    "(default: the Dec 6 season or value run)")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--deep-ita", type=float, default=10.0, help="'deeper skin' = ITA below this")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    a.checkpoint = a.checkpoint or Path({"season": "runs/farl64_season_20261206-183416/best.pt",
                                         "value": "runs/farl64_value_20261206-204032/best.pt"}[a.task])
    a.out = a.out or Path(f"runs/experiments/black_models_lopo_{a.task}.json")

    cfg = load_config(a.config, task=a.task, backbone="farl64")
    dev = get_device(None)
    classes = class_names(a.task)
    cidx = {c: i for i, c in enumerate(classes)}
    sidx = {s: i for i, s in enumerate(SEASONS)}
    target = (lambda season: cidx[season]) if a.task == "season" else (lambda season: cidx[VALUE[season]])

    # Deep Armocromia embeddings (cached by armocromia.embeddings, same row order as annotations).
    df = read_annotations(cfg)
    tr, te = df[df.partition == "train"].reset_index(drop=True), df[df.partition == "test"].reset_index(drop=True)
    Xtr, Xte = backbone_embeddings(cfg, "train"), backbone_embeddings(cfg, "test")
    ytr, yte = tr["class"].map(target).to_numpy(), te["class"].map(target).to_numpy()

    # Weight light-season, deeper-skin train images so light:deep is balanced below --deep-ita.
    skin = pd.read_csv(a.skin).set_index("path")["ITA"]
    ita = tr["path_rgb_original"].map(skin).to_numpy()
    deeper = ita < a.deep_ita
    light = tr["class"].map(VALUE).eq("light").to_numpy()
    boost = (deeper & ~light).sum() / max((deeper & light).sum(), 1)
    w_weighted = np.where(deeper & light, boost, 1.0)
    print(f"deeper-skin train images: {deeper.sum()} ({(deeper & light).sum()} light-season) -> weight {boost:.2f}")

    # The 20 people (originals) and their accepted synthetic variations.
    originals = sorted(p for p in a.people.expanduser().iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    people = [dict(zip(("person", "label", "subtype"), parse_source(p)), path=p) for p in originals]
    Xp = embed_photos([p["path"] for p in people], cfg, CACHE_DIR / "black_models_originals.npz", dev)
    yp = np.array([sidx[season_of(p["subtype"])] for p in people])
    man = pd.read_csv(a.synthetic / "manifest.csv").drop_duplicates("file", keep="last")
    man = man[man.status == "accepted"].reset_index(drop=True)
    Xs = embed_photos([a.synthetic / "accepted" / f for f in man.file], cfg,
                      CACHE_DIR / "black_models_synthetic.npz", dev)
    ys = man.subtype.map(lambda s: target(season_of(s))).to_numpy()

    # Reference: the deployed checkpoint, to confirm this harness reproduces the spreadsheet.
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    assert ck["classes"] == classes, f"{a.checkpoint} has classes {ck['classes']}, expected {classes}"
    ref = Head(Xp.shape[1], len(classes), cfg["head"]["dropout"])
    ref.load_state_dict(ck["head"])
    ref_prob = predict(ref.eval(), Xp)

    variants = {"base": (False, False), "weighted": (True, False), "synth": (False, True), "both": (True, True)}
    probs = {v: np.zeros((a.seeds, len(people), len(classes))) for v in variants}
    da_acc = {v: [] for v in variants}
    for v, (weighted, synth) in variants.items():
        w = w_weighted if weighted else np.ones(len(ytr))
        for seed in range(a.seeds):
            if not synth:  # held-out person is not in training, so one head serves every fold
                head = train_head(Xtr, ytr, w, cfg, seed, len(classes))
                probs[v][seed] = predict(head, Xp)
                da_acc[v].append(float((predict(head, Xte).argmax(1) == yte).mean()))
                continue
            for i, p in enumerate(people):
                keep = (man.person_id != p["person"]).to_numpy()
                X = np.concatenate([Xtr, Xs[keep]])
                y = np.concatenate([ytr, ys[keep]])
                head = train_head(X, y, np.concatenate([w, np.ones(keep.sum())]), cfg, seed, len(classes))
                probs[v][seed, i] = predict(head, Xp[i:i + 1])[0]
                da_acc[v].append(float((predict(head, Xte).argmax(1) == yte).mean()))
            print(f"  {v} seed {seed} done", flush=True)

    is_light = np.array([VALUE[SEASONS[t]] == "light" for t in yp])
    # Given temperature: zero out the two seasons of the other temperature, then argmax.
    same_temp = np.array([[TEMPERATURE[s] == TEMPERATURE[SEASONS[t]] for s in SEASONS] for t in yp])
    rows = {"deployed": ref_prob[None]} | probs
    if a.task == "value":  # P(season) := P(its value); the temperature mask below picks the pair
        rows = {v: P[..., [cidx[VALUE[s]] for s in SEASONS]] for v, P in rows.items()}
    summary = {}
    for mode in ("free", "given_temperature") if a.task == "season" else ("given_temperature",):
        print(f"\n[{mode}] {'variant':10s} {'correct/20':>11s} {'light ok/' + str(is_light.sum()):>11s} "
              f"{'deep ok/' + str((~is_light).sum()):>10s} {'DA test acc':>12s}")
        for v, P in rows.items():
            pred = (P * same_temp if mode == "given_temperature" else P).argmax(2)
            ok = pred == yp
            s = dict(correct=ok.sum(1).tolist(), light_ok=ok[:, is_light].sum(1).tolist(),
                     deep_ok=ok[:, ~is_light].sum(1).tolist(),
                     da_test_acc=None if v == "deployed" else float(np.mean(da_acc[v])))
            summary.setdefault(mode, {})[v] = s
            da = "" if s["da_test_acc"] is None else f"{s['da_test_acc']:.4f}"
            print(f"{'':{len(mode) + 3}s}{v:10s} {np.mean(s['correct']):11.1f} {np.mean(s['light_ok']):11.1f} "
                  f"{np.mean(s['deep_ok']):10.1f} {da:>12s}   per-seed correct {s['correct']}")

    print("\nper person, given temperature: P(true season | temperature), mean over seeds")
    for i, p in enumerate(people):
        cells = []
        for v, P in rows.items():
            q = (P[:, i] * same_temp[i])
            cells.append(f"{v}={np.mean(q[:, yp[i]] / q.sum(1)):.2f}")
        print(f"  {p['person'][:20]:20s} {p['label']:14s} " + " ".join(cells))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"boost_weight": boost, "summary": summary,
                                 "people": [p["person"] for p in people],
                                 "truth": [SEASONS[t] for t in yp],
                                 "probabilities": {v: P.tolist() for v, P in rows.items()}}, indent=2))
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
