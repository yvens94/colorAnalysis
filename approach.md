# Our approach and findings

Status as of 2026-12-06; section 6 (darker skin) added 2026-12-16. Background on the paper, the dataset and the third-party model is in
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

1. **Per-part LAB features.** Run Facer parsing on all 4,920 images and measure skin, hair, eyes and brows separately, which captures skin–hair contrast and hair depth. This is aimed at warm-face light vs deep (Spring vs Autumn), and is also the top cheap lever for darker skin (section 6.7). Skin-only L*/a*/b*/ITA is already done for all images (`runs/cache/skin_tone.csv`).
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

# Section 6 (darker skin); originals folder = labelled photos, label in filename
GEMINI_API_KEY=... uv run python scripts/generate_variations.py <originals> coloranalysisdata/synthetic/black_models
uv run python scripts/eval_black_models.py --task value --people <originals> \
    --synthetic coloranalysisdata/synthetic/black_models --skin runs/cache/skin_tone.csv
uv run python scripts/add_synthetic_to_annotations.py coloranalysisdata/synthetic/black_models
uv run armocromia train --config configs/plus_synthetic.yaml --task value --backbone farl64
```

Data (`coloranalysisdata/`), weights (`weights/`) and outputs (`runs/`) are git-ignored. The dataset must be
obtained separately from the Deep Armocromia authors.

## 6. Darker skin: light seasons are missed (2026-12-12 to 12-16)

A separate check on 20 Black women with professional 12-season analyses (photos in a local folder;
the spreadsheet adds a 21st, Mariah Carey, with no photo). Each has a Monk Skin Tone (MST) rating.

### 6.1 What the model gets wrong

- **The spreadsheet used the app's temperature-given mode:** the true warm/cool was entered for each person, so
  only light vs deep came from the model. In that mode the Dec 6 models score 10–11/20. Choosing freely among
  4 seasons, the season model scores 9/20 and also gets warm/cool wrong for several people (e.g. Denise Vasi →
  Autumn, Unknown girl 5 → Autumn).
- **Every error is a light season called deep:** Spring → Autumn (5/5) and Summer → Winter (5/5). All
  Autumn/Winter women are right. The model never predicts Spring or Summer for this group, and it is ~95–99%
  confident when wrong.

### 6.2 Decision: no MST-based calibration

The proposal was to add Δ·max(0, (MST−4)/6) to the Autumn/Winter logits, with Δ tuned by leave-one-out. Rejected
because:
- **The sign is backwards.** The errors are already toward deep, and a positive Δ pushes further that way.
- **MST doesn't separate right from wrong.** Errors sit at MST 5–6 (and one at MST 2, which the ramp can't touch).
  MST 8 has no errors. MST slightly favours a *true* deep season (AUC 0.67).
- **It scores worse than doing nothing.** Leave-one-out pooled: 10/21, vs 11/21 uncorrected.
- **Banding doesn't rescue it.** A constant light boost for MST 5–7 only peaks at 15/21 in a 0.1-wide window, and
  gives 12–13/21 when tuned on held-out people. Always flipping to light for MST 5–7 gives 12/21 and breaks all 8
  deep-season women in that range.

### 6.3 Training data

Skin-only ITA (Facer LaPa "face" pixels, median L*/b*; lower = deeper) for all 4,918 images with a face
(`runs/cache/skin_tone.csv`):

| Skin depth (ITA) | Images | % Spring/Summer |
|---|---|---|
| Dark (< −30) | 179 | 13% |
| Brown (−30 to 10) | 565 | 27% |
| Tan (10 to 28) | 835 | 40% |
| Intermediate (28 to 41) | 1,122 | 47% |
| Light (41 to 55) | 1,263 | 57% |
| Very light (> 55) | 954 | 58% |

- **The training split is lopsided for deeper skin:** below ITA 10 it holds 142 Spring/Summer vs 421 Autumn/Winter
  images. Only 7 Light Spring/Light Summer images have ITA < −30.
- **Data imbalance isn't the whole story.** Several misclassified women measure lighter than ITA 28 (Unknown girl
  6 at 72, Rihanna at 37), where training is close to 50/50. The model likely also leans on cues such as very dark
  hair and eyes.
- The photo-level ITA moves a lot with lighting, so MST and ITA only roughly agree: Halle Berry (MST 5) measures
  26, Naomi Campbell (MST 6) measures −28.

### 6.4 Synthetic variations (Gemini)

`scripts/generate_variations.py` asks Gemini (`gemini-2.5-flash-image`) for 6 shape-only edits per photo: eyes,
lips ×2, hair ×3. Clothing and head-tilt edits were dropped: clothing is masked out, and tilt is just augmentation.

- **Gemini lightens deeper skin.** Uncorrected, only 4/20 pilot edits kept skin within 3 CIELAB units. The deepest
  skin gained up to +7.6 L*, and nearly all lost red (a* down by up to 6.5). The noise floor (resize + JPEG, no
  edit) is ≤ 0.3.
- **Decision: colour-correct every output.** Shift the whole image in CIELAB until the median skin colour matches
  the source (`skin.match_skin`). The edits only change shape, so restoring the source colour is legitimate.
  Images are still rejected when hair L* drifts by more than 6. Raw outputs are kept in `raw/`.
- **Result: 101 accepted of 120 requested.**
  - Spring: 27 images from 5 people; Summer: 17 from 4; Autumn: 29 from 5; Winter: 28 from 5.
  - 13 were rejected for hair drift.
  - 6 failed: Gemini refused every Nicki Minaj edit.

### 6.5 Retraining the head: leave-one-person-out

Decisions made before running:
- **Evaluation:** the 20 people are the only test set, so each is scored by a head that never saw them *or their
  variations* (`scripts/eval_black_models.py`). The heads are trained on cached FaRL64 embeddings without
  augmentation, with 3 seeds each.
- **Weighting:** the "weighted" variant upweights light-season train images with ITA < 10 by 2.96 (the
  deep:light ratio in that band), set from training data only.
- **Success bar:** at least +3 light-season people correct, at most 1 deep-season person broken, and at most ~1
  point lost on the Deep Armocromia test set. Gains of 1–2 people count as noise.

| Head (season acc given true temperature) | Season task, correct / 20 | Value task, correct / 20 | DA test (season / value) |
|---|---|---|---|
| Deployed Dec 6 checkpoint | 10 | 11 | 0.559 / 0.796 |
| Base | 10.0 | 10.0 | 0.551 / 0.789 |
| + Weighted | 10.0 | 10.3 | 0.543 / 0.795 |
| + Synthetic | 9.0 | 10.7 | 0.547 / 0.793 |
| + Both | 10.0 | 10.0 | 0.543 / 0.790 |

- **Nothing clears the bar.**
  - Weighting does nothing.
  - On the season task, synthetic data moves some light-season women closer (Rihanna 0.10 → 0.48, Unknown girl
    6 0.04 → 0.40) but never past 0.5, and it breaks Unknown girl 5 (Dark Winter, lighter-measuring skin).
  - On the value task, the only flip is Unknown girl 7, at 0.53, in 2 of 3 seeds.
- **Conclusion:** with FaRL frozen, the head can't separate light from deep on darker skin using this data.

### 6.6 Deployable value model with synthetic data

![FaRL64 value model architecture, training and prediction pipelines](docs/farl64-value.png)

`runs/farl64_value_20261212-231304` (git-ignored) uses the full paper recipe with augmentation, on 4,008 + 101
synthetic train images (`scripts/add_synthetic_to_annotations.py`, `configs/plus_synthetic.yaml`).

- **DA test is unchanged:** 0.781 last / 0.795 best, vs 0.782 / 0.796 on Dec 6.
- **On the 20 people it scores 18/20, but that is inflated.** It trained on their variations, so it recognises the
  faces. Nicki Minaj, the only light-season woman with no variations, stays at 0.01.
- **The honest estimate is the leave-one-person-out ~10.7/20.** These 20 people can no longer fairly test any model
  trained on their variations.
- The app shows this as a warning for any checkpoint trained on `annotations_plus_synthetic.csv`, plus a "Known
  limitations" panel.

### 6.7 Next steps for darker skin

1. **More distinct real people:** 30–50 more Black women with professional analyses, mostly light seasons. They
   also give a clean test set.
2. **Explicit per-part colour features** (skin/hair/eye L*, a*, b* and contrast) alongside FaRL. This builds on
   section 2.3 and `skin.py`, and needs no new photos.
3. **Partially unfreeze FaRL,** only after step 1, to limit overfitting.
