"""Paper metrics: accuracy, precision, recall, F1 (weighted, so recall == accuracy as in Tables 2-3), top-k."""

import torch
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)


def top_k_for(task: str) -> int:
    return {"season": 2, "subtype": 3, "value": 1}[task]


@torch.no_grad()
def compute_metrics(logits: torch.Tensor, targets: torch.Tensor, num_classes: int, top_k: int) -> dict:
    logits, targets = logits.cpu(), targets.cpu()
    kw = dict(num_classes=num_classes)
    return {
        "accuracy": MulticlassAccuracy(average="micro", **kw)(logits, targets).item(),
        "precision": MulticlassPrecision(average="weighted", **kw)(logits, targets).item(),
        "recall": MulticlassRecall(average="weighted", **kw)(logits, targets).item(),
        "f1": MulticlassF1Score(average="weighted", **kw)(logits, targets).item(),
        f"top{top_k}": MulticlassAccuracy(average="micro", top_k=top_k, **kw)(logits, targets).item(),
        "confusion_matrix": MulticlassConfusionMatrix(**kw)(logits, targets).tolist(),
    }
