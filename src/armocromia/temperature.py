"""Experiment: season accuracy when the user supplies their temperature (gold/silver test).

Season = temperature (warm/cool) x value (light/deep). The user's temperature is simulated from the
ground-truth season label, optionally flipped with probability `error` to model wrong answers.

- `value` checkpoint: season = (user temperature, predicted light/deep).
- `season` checkpoint: keep only the two seasons matching the user temperature, take the argmax.
"""

import json
from pathlib import Path

import torch

from .data import ArmocromiaDataset
from .device import get_device
from .labels import SEASONS, TEMPERATURE, VALUE, display, season_from
from .models import build_classifier
from .train import make_loader, predict_loader
from .transforms import eval_transform

ERROR_RATES = (0.0, 0.1, 0.2, 0.3)


def seasons_given_temperature(probs: torch.Tensor, classes: list[str], task: str, warm: torch.Tensor) -> torch.Tensor:
    """Season index (into SEASONS) per image, given the told temperature (True = warm)."""
    if task == "value":
        value = [classes[i] for i in probs.argmax(1).tolist()]
        return torch.tensor([SEASONS.index(season_from("warm" if w else "cool", v))
                             for w, v in zip(warm.tolist(), value)])
    if task == "season":
        is_warm = torch.tensor([TEMPERATURE[c] == "warm" for c in classes])
        allowed = is_warm[None, :] == warm[:, None]
        pred = (probs * allowed).argmax(1)
        return torch.tensor([SEASONS.index(classes[i]) for i in pred.tolist()])
    raise ValueError(f"temperature experiment supports value/season checkpoints, not {task!r}")


def run(checkpoint: str | Path, partition: str = "test", repeats: int = 200, seed: int = 0,
        device: str | None = None) -> dict:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg, classes, task = ckpt["config"], ckpt["classes"], ckpt["config"]["task"]
    dev = get_device(device)
    model = build_classifier(cfg, len(classes))
    model.head.load_state_dict(ckpt["head"])
    model.to(dev)

    ds = ArmocromiaDataset(cfg, partition, eval_transform(cfg))
    logits, _ = predict_loader(model, make_loader(ds, cfg, False), dev)
    probs = logits.softmax(1)
    y = torch.tensor([SEASONS.index(c) for c in ds.df["class"]])
    true_warm = torch.tensor([TEMPERATURE[c] == "warm" for c in ds.df["class"]])
    true_deep = torch.tensor([VALUE[c] == "deep" for c in ds.df["class"]])

    # Value (light/deep) accuracy implied by the model's own prediction.
    if task == "value":
        pred_deep = torch.tensor([classes[i] == "deep" for i in probs.argmax(1).tolist()])
    else:
        pred_deep = torch.tensor([VALUE[classes[i]] == "deep" for i in probs.argmax(1).tolist()])

    g = torch.Generator().manual_seed(seed)
    by_error = {}
    for err in ERROR_RATES:
        accs = []
        for _ in range(repeats if err else 1):
            told = true_warm ^ (torch.rand(len(y), generator=g) < err)
            accs.append((seasons_given_temperature(probs, classes, task, told) == y).float().mean())
        accs = torch.stack(accs)
        by_error[f"{int(err * 100)}%"] = {"season_acc": accs.mean().item(), "std": accs.std().item() if len(accs) > 1 else 0.0}

    pred = seasons_given_temperature(probs, classes, task, true_warm)
    cm = torch.zeros(4, 4, dtype=torch.long)
    for t, p in zip(y.tolist(), pred.tolist()):
        cm[t, p] += 1
    result = {
        "checkpoint": str(checkpoint),
        "task": task,
        "partition": partition,
        "value_acc": (pred_deep == true_deep).float().mean().item(),
        "season_acc_by_user_error": by_error,
        "per_season_recall_perfect_temperature": {
            display(s): (cm[i, i] / cm[i].sum()).item() for i, s in enumerate(SEASONS)},
        "confusion_perfect_temperature": {"classes": [display(s) for s in SEASONS], "matrix": cm.tolist()},
    }
    if task == "season":
        result["season_acc_without_temperature"] = (torch.tensor(
            [SEASONS.index(classes[i]) for i in probs.argmax(1).tolist()]) == y).float().mean().item()
    out = Path(checkpoint).with_name(f"{Path(checkpoint).stem}_temperature_{partition}.json")
    out.write_text(json.dumps(result, indent=2))
    return result
