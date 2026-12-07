import argparse
import json
from pathlib import Path


def cmd_train(a):
    from .config import load_config
    from .train import train

    cfg = load_config(a.config, task=a.task, backbone=a.backbone, **{"train.epochs": a.epochs})
    train(cfg, a.device)


def cmd_evaluate(a):
    import torch

    from .data import ArmocromiaDataset
    from .device import get_device
    from .metrics import compute_metrics, top_k_for
    from .models import build_classifier
    from .train import make_loader, predict_loader
    from .transforms import eval_transform

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    cfg, classes = ckpt["config"], ckpt["classes"]
    dev = get_device(a.device)
    model = build_classifier(cfg, len(classes))
    model.head.load_state_dict(ckpt["head"])
    model.to(dev)
    ds = ArmocromiaDataset(cfg, a.partition, eval_transform(cfg))
    m = compute_metrics(*predict_loader(model, make_loader(ds, cfg, False), dev), len(classes), top_k_for(cfg["task"]))
    print(json.dumps({"classes": classes, **m}, indent=2))


def cmd_evaluate_hf(a):
    import torch

    from .config import load_config
    from .data import ArmocromiaDataset
    from .device import get_device
    from .external import hf_transform, load_hf_effnetv2s
    from .labels import SEASONS, SUBTYPES, season_of
    from .metrics import compute_metrics
    from .train import make_loader, predict_loader

    cfg = load_config(a.config, task="subtype")
    dev = get_device(a.device)
    model = load_hf_effnetv2s().to(dev)
    ds = ArmocromiaDataset(cfg, a.partition, hf_transform())
    logits, targets = predict_loader(model, make_loader(ds, cfg, False), dev)

    # Collapse 12 sub-types to 4 seasons by summing probabilities.
    probs = logits.softmax(1)
    idx = torch.tensor([SEASONS.index(season_of(s)) for s in SUBTYPES])
    season_probs = torch.zeros(len(probs), 4).index_add_(1, idx, probs)
    season_targets = idx[targets]
    print(json.dumps({
        "subtype": compute_metrics(logits, targets, 12, 3),
        "season_collapsed": compute_metrics(season_probs, season_targets, 4, 2),
    }, indent=2))


def cmd_temperature(a):
    from .temperature import run

    r = run(a.checkpoint, a.partition, device=a.device)
    if "season_acc_without_temperature" in r:
        print(f"season acc without temperature: {r['season_acc_without_temperature']:.3f}")
    print(f"value (light/deep) acc: {r['value_acc']:.3f}")
    for err, v in r["season_acc_by_user_error"].items():
        print(f"user temperature wrong {err:>4} -> season acc {v['season_acc']:.3f}")
    print("per-season recall (perfect temperature):",
          {k: round(v, 3) for k, v in r["per_season_recall_perfect_temperature"].items()})


def cmd_lightness(a):
    from .config import load_config
    from .lightness import run

    r = run(load_config(a.config, backbone=a.backbone), a.device)
    print(f"empty masks: {r['n_empty_masks']}")
    print(f"{'model':<24} {'value acc':>9} {'train':>6} {'warm':>6} {'cool':>6}  season(no temp)")
    for name, v in r["value"].items():
        s4 = r["season_4class"].get(name, float("nan"))
        print(f"{name:<24} {v['value_acc']:>9.3f} {v['train_acc']:>6.3f} {v['value_acc_warm_faces']:>6.3f} "
              f"{v['value_acc_cool_faces']:>6.3f}  {s4:.3f}")
    print("best single LAB features (value acc):",
          {k: round(v, 3) for k, v in list(r["single_lab_feature_value_acc"].items())[:6]})


def cmd_predict(a):
    from PIL import Image

    from .predict import Predictor

    predictor = Predictor(a.checkpoint, a.device, preprocess=not a.no_preprocess)
    for path in a.images:
        print(json.dumps({"image": path, **predictor(Image.open(path), a.top_k, a.temperature)}, indent=2))


def cmd_preprocess(a):
    from PIL import Image

    from .device import get_device
    from .preprocess import FacePreprocessor, NoFaceError

    pre = FacePreprocessor(get_device(a.device))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in map(Path, a.images):
        try:
            r = pre(Image.open(path))
        except NoFaceError as e:
            print(f"{path}: {e}")
            continue
        r.masked.save(out / f"{path.stem}_masked.png")
        r.mask.save(out / f"{path.stem}_mask.png")
        print(f"{path}: ok (face score {r.face_score:.2f})")


def main():
    p = argparse.ArgumentParser(prog="armocromia")
    p.add_argument("--device", help="mps | cuda | cpu (default: best available)")
    sub = p.add_subparsers(required=True)

    t = sub.add_parser("train", help="train a head on a frozen backbone")
    t.add_argument("--config", default="configs/baseline.yaml")
    t.add_argument("--task", choices=["season", "subtype", "value"])
    t.add_argument("--backbone", choices=["farl16", "farl64", "resnext50"])
    t.add_argument("--epochs", type=int)
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate", help="evaluate a checkpoint on a dataset partition")
    e.add_argument("checkpoint")
    e.add_argument("--partition", default="test")
    e.set_defaults(fn=cmd_evaluate)

    eh = sub.add_parser("evaluate-hf", help="evaluate the third-party HF EfficientNetV2-S 12-class model")
    eh.add_argument("--config", default="configs/baseline.yaml")
    eh.add_argument("--partition", default="test")
    eh.set_defaults(fn=cmd_evaluate_hf)

    te = sub.add_parser("temperature-experiment",
                        help="season accuracy when the user supplies warm/cool (value or season checkpoint)")
    te.add_argument("checkpoint")
    te.add_argument("--partition", default="test")
    te.set_defaults(fn=cmd_temperature)

    le = sub.add_parser("lightness-experiment",
                        help="light/deep from CIELAB color features vs frozen-backbone embeddings")
    le.add_argument("--config", default="configs/baseline.yaml")
    le.add_argument("--backbone", choices=["farl16", "farl64", "resnext50"])
    le.set_defaults(fn=cmd_lightness)

    pr = sub.add_parser("predict", help="predict season/sub-type for photos")
    pr.add_argument("checkpoint")
    pr.add_argument("images", nargs="+")
    pr.add_argument("--top-k", type=int, default=3)
    pr.add_argument("--temperature", choices=["warm", "cool"],
                    help="user's own answer to the gold (warm) / silver (cool) test")
    pr.add_argument("--no-preprocess", action="store_true", help="inputs are already RGB-M masked images")
    pr.set_defaults(fn=cmd_predict)

    pp = sub.add_parser("preprocess", help="run the Facer masking pipeline and save RGB-M images")
    pp.add_argument("images", nargs="+")
    pp.add_argument("--out", default="runs/preprocessed")
    pp.set_defaults(fn=cmd_preprocess)

    a = p.parse_args()
    a.fn(a)
