import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ArmocromiaDataset
from .device import get_device, seed_everything
from .metrics import compute_metrics, top_k_for
from .models import build_classifier
from .transforms import eval_transform, train_transform


def make_loader(ds, cfg: dict, shuffle: bool) -> DataLoader:
    workers = cfg["train"]["num_workers"]
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=shuffle,
                      num_workers=workers, persistent_workers=workers > 0)


@torch.no_grad()
def predict_loader(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits, targets = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        targets.append(y)
    return torch.cat(logits), torch.cat(targets)


def save_checkpoint(path: Path, model, cfg: dict, classes: list[str], epoch: int, metrics: dict) -> None:
    torch.save({"head": model.head.state_dict(), "config": cfg, "classes": classes,
                "epoch": epoch, "metrics": metrics}, path)


def train(cfg: dict, device: str | None = None) -> Path:
    seed_everything(cfg["train"]["seed"])
    dev = get_device(device)

    train_ds = ArmocromiaDataset(cfg, "train", train_transform(cfg))
    test_ds = ArmocromiaDataset(cfg, "test", eval_transform(cfg))
    classes, k = train_ds.classes, top_k_for(cfg["task"])
    train_loader, test_loader = make_loader(train_ds, cfg, True), make_loader(test_ds, cfg, False)

    model = build_classifier(cfg, len(classes)).to(dev)
    t = cfg["train"]
    opt = torch.optim.AdamW(model.head.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, **t["scheduler"])
    loss_fn = nn.CrossEntropyLoss()

    run_dir = Path(cfg["output_dir"]) / f"{cfg['backbone']}_{cfg['task']}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"device={dev} train={len(train_ds)} test={len(test_ds)} classes={len(classes)} -> {run_dir}")

    history, best = [], None
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{t['epochs']}", leave=False):
            x, y = x.to(dev), y.to(dev)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        sched.step()

        m = compute_metrics(*predict_loader(model, test_loader, dev), len(classes), k)
        row = {"epoch": epoch, "train_loss": total / n, "lr": sched.get_last_lr()[0],
               **{key: v for key, v in m.items() if key != "confusion_matrix"}}
        history.append(row)
        print(" ".join(f"{key}={v:.4f}" if isinstance(v, float) else f"{key}={v}" for key, v in row.items()))

        # The paper has no validation split; "best" is selected on test as the authors appear to have
        # done (optimistic). "last" is the unbiased number.
        if best is None or m["accuracy"] > best["accuracy"]:
            best = {**m, "epoch": epoch}
            save_checkpoint(run_dir / "best.pt", model, cfg, classes, epoch, m)

    save_checkpoint(run_dir / "last.pt", model, cfg, classes, t["epochs"], m)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps({"classes": classes, "last": m, "best_on_test": best}, indent=2))
    print(f"last: acc={m['accuracy']:.4f} top{k}={m[f'top{k}']:.4f} | "
          f"best-on-test (epoch {best['epoch']}): acc={best['accuracy']:.4f}")
    return run_dir
