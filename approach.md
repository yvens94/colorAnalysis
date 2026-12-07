# Our approach and findings

Status as of 2026-12-06. Background on the paper, the dataset and the third-party model is in
[prev_approach.md](prev_approach.md). This file covers what *we* built and measured.

All numbers are on the official Deep Armocromia **test split** (912 images, all CelebA). The dataset has
no validation split, so any "best-on-test" checkpoint number is optimistic.

## 1. Pipeline (v0 = paper baseline)

- PyTorch on Apple Silicon (MPS), uv project, package `armocromia` with CLI `uv run armocromia ...`.
- Paper recipe reproduced exactly: frozen FaRL ViT-B/16 (ep64) plus a small head FC(512→256)-ReLU-Dropout(0.5)-FC.
  Optimiser AdamW lr 1e-3, wd 1e-5; cosine warm restarts (T0=10); batch 64; 50 epochs; paper augmentations.
  Input is the RGB-M masked images.
- Our assumptions where the paper is silent: resize 256 → crop 224, scheduler stepped per epoch, seed 42.
- Prediction pipeline: Facer face detection and parsing produce an RGB-M style mask, then the model predicts top-k.
  An optional `--temperature warm|cool` comes from the user's gold/silver test.
- Third-party HF EfficientNetV2-S 12-class model integrated for comparison (`evaluate-hf`).

## 2. Results

### 2.1 Baseline: FaRL64, 4 seasons

| | Accuracy | Top-2 |
|---|---|---|
| Best-on-test checkpoint (epoch 3) | 0.559 | 0.836 |
| Last epoch (50) | 0.533 | 0.827 |
| HF EfficientNetV2-S, collapsed 12→4 | 0.532 | 0.825 |

- **Overfitting:** train accuracy reaches 0.88 by epoch 50, and test accuracy peaks at epoch 3.
- **Per-season recall (last epoch):** Winter 0.69, Autumn 0.49, Spring 0.48, Summer 0.43. The confusion pattern matches the paper's.
- **Axis accuracy:** the model gets light vs deep right about 79% of the time, but warm vs cool only 66–70%. **Temperature is the hard axis.**

### 2.2 Temperature known (simulated gold/silver test)

Season = temperature × value, so once the user supplies warm/cool, only light vs deep is left to predict.

| Model | Season acc, perfect user | 10% user error | 20% | 30% |
|---|---|---|---|---|
| Season model restricted by temperature (best-on-test) | 0.798 | 0.719 | 0.638 | 0.559 |
| Dedicated light/deep model (best epoch 12 / last) | 0.796 / 0.782 | | | |

- **Large jump:** season accuracy goes from 0.53–0.56 to about 0.80 with a correct temperature.
- **No dedicated light/deep model needed:** it adds nothing, so one season model plus the user's temperature is enough.
- **The user's answer must be reliable:** at 30% user error, accuracy drops back to the no-temperature baseline.

### 2.3 Explicit CIELAB lightness features

Each model below is a logistic regression (C chosen by 5-fold CV on train only) on cached features. The features:
- 25 CIELAB statistics computed inside the mask: L* percentiles, mean and std; contrast; shares of dark and bright pixels; a*/b*/chroma; and bright-half (skin-ish) undertone;
- FaRL64 embeddings.

| Features | Light/deep (= season acc given temp) | Warm faces | Cool faces | 4 seasons, no temp |
|---|---|---|---|---|
| LAB only (25 numbers) | 0.734 | 0.658 | 0.811 | 0.525 |
| LAB only, gradient boosting | 0.739 | 0.684 | 0.796 | – |
| FaRL64 only | 0.783 | 0.745 | 0.822 | 0.544 |
| **FaRL64 + LAB** | **0.805** | **0.760** | **0.851** | **0.556** |

- **Best result so far, selected without test peeking:** FaRL64+LAB beats FaRL-only significantly (McNemar: 29 fixed vs 9 broken, p = 0.002).
- **Mean lightness is a strong signal:** L* mean alone reaches 0.740 on light/deep. The 25 LAB numbers come close to FaRL's 512-dim embedding on 4 seasons (0.525 vs 0.544).
- **Warm faces are consistently harder** (Spring vs Autumn).
- **Limitation:** the dataset mask merges hair, skin, eyes, brows and lips, so part-specific color isn't measured directly.

## 3. Takeaways

1. The FaRL baseline reproduces the paper (about 0.53–0.56 on 4 seasons).
2. Warm vs cool is the bottleneck. Asking the user (gold/silver test) is the single biggest win, taking season accuracy to about 0.80.
3. Explicit lightness features add a small, significant gain on top of FaRL (0.805).

## 4. Next steps

1. **Per-part LAB features.** Run Facer parsing on all 4,920 images and measure skin, hair, eyes and brows separately, which captures skin–hair contrast and hair depth. This is aimed at warm-face light vs deep (Spring vs Autumn).
2. **A validation split carved from train,** with early stopping. Test-selected checkpoints overstate accuracy.
3. Use temperature-related color features (skin b*/a*, hue) to help predict warm vs cool when the user doesn't know.
4. Validate the Facer preprocessing on real (non-dataset) photos.
5. Possibly train sub-types (12 classes) once the 4-season pipeline is solid.

## 5. Reproduce

```bash
uv sync
bash scripts/download_weights.sh                        # FaRL ep16/ep64 -> weights/
uv run armocromia train --task season --backbone farl64 # ~50 epochs on MPS
uv run armocromia train --task value  --backbone farl64
uv run armocromia temperature-experiment runs/<season_run>/best.pt
uv run armocromia lightness-experiment --backbone farl64
uv run armocromia evaluate-hf
```

Data (`coloranalysisdata/`), weights (`weights/`) and outputs (`runs/`) are git-ignored. The dataset must be
obtained separately from the Deep Armocromia authors.
