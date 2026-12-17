# Armocromia classification

Seasonal color analysis (Armocromia) from face photos, trained on the
[Deep Armocromia](https://github.com/lorenzo-stacchio/Deep-Armocromia) dataset
(Stacchio et al., *Deep Armocromia: A Novel Dataset for Face Seasonal Color Analysis and
Classification*, ECCV 2024 Workshops). Runs on Apple Silicon (MPS), CUDA or CPU.

Version 0 reproduces the paper's baseline exactly; improvements come after.

## Setup

```bash
uv sync                        # creates .venv with Python 3.12, PyTorch (MPS), timm, open_clip, Facer, ...
scripts/download_weights.sh    # FaRL backbones -> weights/
```

The dataset is expected at `coloranalysisdata/data/release/`:

```
annotations.csv   one row per image: class, sub_class, partition, celeba, 3 image paths
RGB/              original images          {train,test}/{season}/{sub_type}/...
RGB-M/            masked images (model input)
BM/               binary masks
```

The path is set by `data.root` in `configs/baseline.yaml`.

## Usage

All commands run from the project root. `uv run` uses the project's virtual environment, so no
activation is needed. Every `armocromia` command picks the best device automatically
(MPS → CUDA → CPU); force one with the global flag, placed **before** the sub-command:
`uv run armocromia --device cpu evaluate ...`.

### `scripts/download_weights.sh` — get the FaRL backbones

Downloads the two FaRL ViT-B/16 checkpoints used by the paper from the FaRL GitHub releases into
`weights/`:

- `FaRL-Base-Patch16-LAIONFace20M-ep16.pth` → backbone `farl16`
- `FaRL-Base-Patch16-LAIONFace20M-ep64.pth` → backbone `farl64`

Files already present are skipped, so it is safe to re-run. Only needed for the FaRL backbones:
`resnext50` downloads its ImageNet weights automatically on first use (into `~/.cache/torch`).

### `armocromia train` — train one model

```bash
uv run armocromia train --task season --backbone farl64
uv run armocromia train --task subtype --backbone farl16 --epochs 5    # quick check
```

| Option | Values | Default |
|---|---|---|
| `--task` | `season` (4) · `subtype` (12) · `value` (2: light/deep) | `task` in config (`season`) |
| `--backbone` | `farl16` · `farl64` · `resnext50` | `backbone` in config (`farl64`) |
| `--epochs` | integer | 50 |
| `--config` | path to a YAML config | `configs/baseline.yaml` |

What it does:

1. Loads the `train` partition (4,008 images) with the paper's augmentation and the `test` partition
   (912) without augmentation, reading the column set by `data.image_column` (masked RGB-M images).
2. Builds the frozen backbone + trainable head and trains **only the head** with AdamW and cosine
   warm restarts.
3. After every epoch evaluates on test and prints loss, learning rate, accuracy, precision, recall,
   F1 and top-k (top-2 for season, top-3 for sub-type).

Takes ~35 s/epoch on Apple Silicon, ~30 min for the full 50 epochs. Output goes to
`runs/<backbone>_<task>_<timestamp>/`:

| File | Contents |
|---|---|
| `config.json` | the exact config used, including CLI overrides |
| `history.json` | per-epoch loss, learning rate and test metrics |
| `metrics.json` | final metrics + confusion matrix for `last` and `best_on_test` |
| `last.pt` | head weights after the final epoch — **use this for honest numbers** |
| `best.pt` | head weights from the epoch with the best test accuracy (paper-style, optimistic) |

Checkpoints hold only the head, config and class list; the frozen backbone is rebuilt from
`weights/` when loading, so keep `weights/` in place.

### `scripts/run_baseline.sh` — reproduce the paper's tables

```bash
scripts/run_baseline.sh               # 6 runs x 50 epochs, ~3 h on MPS
scripts/run_baseline.sh --epochs 1    # extra arguments are passed to every train call
```

Runs `armocromia train` for every combination of task (`season`, `subtype`) and backbone
(`farl16`, `farl64`, `resnext50`), i.e. the six rows of paper Tables 2 and 3, one after another.
Stops at the first failure. Compare each run's `metrics.json` with the paper numbers below.

### `armocromia evaluate` — score a trained checkpoint

```bash
uv run armocromia evaluate runs/<run>/last.pt
uv run armocromia evaluate runs/<run>/last.pt --partition train    # check over/under-fitting
```

Rebuilds the model from the checkpoint, runs it on a dataset partition (`test` by default) without
augmentation, and prints JSON: class list, accuracy, weighted precision/recall/F1, top-k accuracy and
the confusion matrix (rows = true class, columns = predicted, in class-list order).

### `armocromia preprocess` — run the face-masking step on photos

```bash
uv run armocromia preprocess photo1.jpg photo2.png --out runs/preprocessed
```

Applies the same pipeline the dataset was built with, so you can see exactly what the model will
receive:

1. Facer RetinaFace detects faces; the largest one is kept.
2. Facer FaRL LaPa parser labels every pixel (skin, brows, eyes, nose, lips, mouth, hair, background).
3. All non-background parts are merged into one mask; everything else is set to black.
4. The image is cropped to the mask's bounding box plus a 5% margin.

Writes `<name>_masked.png` (model input) and `<name>_mask.png` (binary mask) per photo and prints the
face-detection score. Photos with no detected face are reported and skipped. Facer downloads its
detector and parser models the first time it runs.

### `armocromia predict` — classify new photos

```bash
uv run armocromia predict runs/<run>/last.pt photo.jpg
uv run armocromia predict runs/<run>/last.pt a.jpg b.jpg --top-k 5
uv run armocromia predict runs/<run>/last.pt masked.png --no-preprocess
```

Runs the full inference pipeline: preprocessing (as above) → resize/normalise → model → softmax.
Prints JSON per image with the `top` k classes (Italian label, English name, probability). For
`subtype` models it also prints `season`: the four seasons ranked by the sum of their sub-type
probabilities. Use `--no-preprocess` when the input is already a masked RGB-M image (e.g. from the
dataset or from `armocromia preprocess`).

Top-1 is right only about half the time for seasons and a third for sub-types (see results below),
so show users the top-2/top-3 list rather than a single answer.

### Interactive image testing

```bash
uv sync
uv run streamlit run app.py
```

Opens a local UI for uploading a portrait and running it through the selected checkpoint. Choose a
`best.pt` or `last.pt` run, select a device, and keep preprocessing enabled for ordinary photos.
Turn preprocessing off only for an image that is already RGB-M masked. Season and value checkpoints
also accept an optional warm/cool temperature input.

### `armocromia evaluate-hf` — score the third-party Hugging Face model

```bash
uv run armocromia evaluate-hf
uv run armocromia evaluate-hf --partition train
```

Downloads `menes000/armocromia-12-season-effnetv2s` into `weights/hf/` on first run, evaluates it on
our split and prints JSON with two blocks: `subtype` (12-class metrics) and `season_collapsed`
(sub-type probabilities summed into the 4 seasons). See [Third-party reference model](#third-party-reference-model).

### Temperature experiment — `--task value` and `armocromia temperature-experiment`

Question: does season prediction improve if the user tells us their temperature (gold → warm,
silver → cool)? Season = temperature × value (Spring warm/light, Summer cool/light, Autumn warm/deep,
Winter cool/deep), so with temperature known the model only has to predict light vs deep.

```bash
uv run armocromia train --task value --backbone farl64            # 2-class light/deep model
uv run armocromia temperature-experiment runs/<value_run>/last.pt   # also accepts a season checkpoint
uv run armocromia predict runs/<value_run>/last.pt photo.jpg --temperature warm
```

`temperature-experiment` simulates the user's answer from the ground-truth season, also with 10/20/30%
wrong answers, and prints season accuracy for each, light/deep accuracy and per-season recall. Results
are saved next to the checkpoint as `<checkpoint>_temperature_<partition>.json`. With a season
checkpoint it keeps only the two seasons matching the told temperature.

`predict --temperature warm|cool` adds `season_given_temperature` to the output (value or season models).

### Lightness experiment — `armocromia lightness-experiment`

```bash
uv run armocromia lightness-experiment          # ~3.5 min first time, seconds once cached
```

Tests whether explicit CIELAB color statistics (lightness percentiles, contrast, dark-pixel fractions,
a*/b*/chroma) of the masked face improve light-vs-deep prediction. Computes and caches FaRL embeddings
and LAB features in `runs/cache/`, fits logistic regression (C by 5-fold CV on train) on LAB only, FaRL
only and FaRL + LAB, plus gradient boosting on LAB, and prints test light/deep accuracy (overall, warm
faces, cool faces), train accuracy and 4-season accuracy. Full results:
`runs/experiments/lightness_<backbone>.json`. See `prev_approach.md` §7.3.

### `pytest` — tests

```bash
uv run pytest -q
```

Checks config overrides, label lists, that only the head receives gradients, metric computation and
(if the dataset is extracted) dataset sizes, class coverage and transform output shape. Runs in a few
seconds and needs no model weights.

## Layout

```
configs/baseline.yaml      paper hyper-parameters (assumptions marked)
src/armocromia/
  data.py                  annotations.csv -> Dataset (season: 4 classes, subtype: 12)
  labels.py                class lists, Italian -> English names
  transforms.py            paper augmentation, CLIP / ImageNet normalisation
  models.py                frozen FaRL16/FaRL64/ResNeXt50 + FC-ReLU-Dropout-FC head
  train.py                 AdamW + cosine warm restarts, per-epoch test metrics
  metrics.py               accuracy, weighted P/R/F1, top-k, confusion matrix
  preprocess.py            Facer: detect -> parse -> merge face-part masks -> black out -> crop
  predict.py               Predictor: photo -> season / sub-type probabilities
  external.py              adapter for the third-party HF EfficientNetV2-S model
  config.py, device.py     YAML loading with overrides; MPS/CUDA/CPU selection, seeding
  cli.py                   `armocromia` command
scripts/
  download_weights.sh      FaRL ep16/ep64 checkpoints -> weights/
  run_baseline.sh          6 paper runs (2 tasks x 3 backbones)
tests/test_pipeline.py     fast unit tests
prev_approach.md           notes on the paper, the HF model and dataset findings
```

## Baseline (paper Sec. 4)

| | Paper |
|---|---|
| Input | RGB-M (masked face) images, 224×224 |
| Backbone | frozen FaRL ViT-B/16 (LAION-Face, ep16 / ep64) or ImageNet ResNeXt50 |
| Head | FC(d→d/2) → ReLU → Dropout(0.5) → FC(d/2→4 or 12) |
| Augmentation | random crop, h-flip 0.5, color jitter (b 0.4, c 0.2, s 0.2), sharpness 2 @ p 0.2 |
| Optimisation | AdamW lr 1e-3, wd 1e-5, CosineAnnealingWarmRestarts (T0 10, min 1e-5), batch 64, 50 epochs |
| Reported | season: FaRL64 acc 0.554 / top-2 0.808 · subtype: FaRL16 acc 0.318 / top-3 0.663 |

Not specified by the paper, chosen here: resize 256 → random/center crop 224; scheduler stepped per
epoch; FaRL feature = 512-d CLIP image embedding; weighted averaging for P/R/F1.

The paper has no validation split. `best.pt` is selected on test (as the authors appear to have done,
so it is optimistic); `last.pt` is the unbiased number.

## Third-party reference model

`menes000/armocromia-12-season-effnetv2s` on the Hugging Face Hub (not by the paper authors):
EfficientNetV2-S fine-tuned end-to-end on the 12 sub-types. Loaded by `src/armocromia/external.py`
(the hub repo has no timm config, so `timm.create_model("hf-hub:...")` does not work).

```bash
uv run armocromia evaluate-hf      # downloads to weights/hf/, evaluates on our test split
```

Measured on our test split (912): sub-type acc 0.281 / top-3 0.616; collapsed to seasons acc 0.532 /
top-2 0.825. (Model card claims 0.290 / 0.645.) Train split: 0.499 sub-type acc.

## Known dataset caveats

- The test split is 100% CelebA (912 images); all 1,939 social-media ("Pivotal") images are in train.
  Test scores do not measure performance on in-the-wild photos.
- CelebA masks appear to come from CelebAMask-HQ, Pivotal masks from Facer. Inference always uses
  Facer (`preprocess.py`), so ~60% of training masks come from a different source than inference masks.
- `annotations.csv` has CRLF line endings and filenames containing commas — always read it with a CSV parser.
