# Previous approaches — reference notes

What we learned from prior work on Armocromia classification, and from inspecting the data.
Compiled 2026-12-06.

---

## 1. The task

Armocromia (Italian seasonal color analysis, Flow Theory) assigns a person a color palette from
skin, hair and eye color, judged on four properties:

- **Temperature / undertone**: warm ↔ cool
- **Value**: light ↔ deep
- **Intensity / chroma**: bright ↔ soft
- **Contrast** between skin, hair and eyes

Labels: **4 seasons** → **12 sub-types** (season + its dominant trait).

| Season (dataset label) | Sub-types |
|---|---|
| Spring (`primavera`) | warm, light, bright |
| Summer (`estate`) | cool, light, soft |
| Autumn (`autunno`) | warm, deep, soft |
| Winter (`inverno`) | cool, deep, bright |

Sub-type descriptors cut across seasons (e.g. *deep* exists in Autumn and Winter), which is where
most model confusion happens.

---

## 2. Deep Armocromia paper (dataset authors)

Stacchio, Paolanti, Spigarelli, Frontoni. *Deep Armocromia: A Novel Dataset for Face Seasonal Color
Analysis and Classification.* ECCV 2024 Workshops (Fashion AI), LNCS 15623, pp. 352–367, 2025.
DOI 10.1007/978-3-031-91569-7_22. Repo: github.com/lorenzo-stacchio/Deep-Armocromia (docs + README only,
no training code). Funded by Moda Metrics s.r.l.

### Data collection
- **Pivotal set**: ~1,939 social-media images of known celebrities with an established Armocromia
  analysis (paper says >250 identities).
- **CelebA set**: 3,000 random CelebA images annotated by trained students by visual comparison with
  the pivotal identities → 2,981 kept.
- Total **4,920** images. Duplicates removed with average perceptual hash (16-bit).
- Annotators: students trained in two lectures, supervised by an Armocromia expert. Single label per image.

### Preprocessing
1. Pivotal set: **Facer** (FaRL-based) face detection + parsing.
2. Merge hair, skin, nose, brows, eyes, mouth masks into one binary mask.
3. Black out everything else; crop to the face. Masks checked by hand, bad ones fixed in GIMP.
4. CelebA: masks "already provided" (appear to be CelebAMask-HQ annotations, see §4).

### Model
- **Frozen** pre-trained backbone + trainable head ("classic fine-tuning"):
  - FaRL ViT-B/16 (CLIP architecture, pre-trained on LAION-Face 20M) for 16 and 64 epochs → FaRL16, FaRL64
  - ResNeXt50 (ImageNet)
- Head: `FC(d → d/2) → ReLU → Dropout(0.5) → FC(d/2 → 4 or 12)`.
- Separate models for the 4-class and 12-class tasks.

### Training
- Input: RGB-M (masked) images resized to 224×224.
- Augmentation: random crop, horizontal flip p=0.5, ColorJitter(brightness 0.4, contrast 0.2,
  saturation 0.2), RandomAdjustSharpness(2, p=0.2).
- AdamW lr 1e-3, weight decay 1e-5; CosineAnnealingWarmRestarts (restart "every 10 iterations",
  eta_min 1e-5); batch 64; 50 epochs.
- PyTorch 2.3, torchvision 0.18, timm 0.8.3, TorchMetrics 1.4; RTX 4070 8 GB.

### Results (test split, 912 images)

Season (4 classes):

| Backbone | Acc | Prec | Rec | F1 | Top-2 |
|---|---|---|---|---|---|
| FaRL16 | 0.525 | 0.518 | 0.525 | 0.516 | 0.815 |
| **FaRL64** | **0.554** | 0.553 | 0.554 | 0.548 | 0.808 |
| ResNeXt50 | 0.513 | 0.516 | 0.513 | 0.502 | 0.789 |

Sub-type (12 classes):

| Backbone | Acc | Prec | Rec | F1 | Top-3 |
|---|---|---|---|---|---|
| **FaRL16** | **0.318** | 0.317 | 0.318 | 0.310 | 0.663 |
| FaRL64 | 0.313 | 0.307 | 0.313 | 0.308 | 0.651 |
| ResNeXt50 | 0.281 | 0.262 | 0.281 | 0.250 | 0.614 |

Recall == accuracy in their tables → P/R/F1 are weighted averages.

### Error patterns reported
- Season: Autumn → Winter (80 cases), Summer ↔ Spring (59 / 44). Winter easiest (193 correct).
- Sub-type: Autumn Deep → Winter Deep (19), Summer Cool ↔ Winter Cool (13 / 12),
  Spring Bright confused with Spring Light / Warm.
- Face-specific backbones (FaRL) beat ImageNet ResNeXt, but only by a few points.

### Authors' suggested future work
Hierarchical and ordinal learning (season → sub-type structure), more data, comparison with classical
(non-DL) color pipelines.

### Gaps / ambiguities in the paper
- Random crop size and resize policy not specified.
- Scheduler period "10 iterations" — epochs or steps unclear.
- Which FaRL feature (512-d projected embedding vs 768-d token) not stated.
- **No validation split**; released checkpoint name (`best_model_…FaRL64_50.pth`) suggests best-on-test
  model selection → reported numbers likely optimistic.
- Color jitter (brightness ±40%, saturation) alters value/intensity, which are part of the label.

---

## 3. Third-party model: `menes000/armocromia-12-season-effnetv2s` (Hugging Face)

Not by the paper authors. Published 2026-10-03, 0 downloads at time of check. License "research-only",
pointing at the Deep Armocromia repo. Trained on `menes000/armocromia-12-season`, which appears to be a
public re-upload of the (password-protected, research-only) Deep Armocromia data — do not depend on it
beyond research comparison.

### Model
- `tf_efficientnetv2_s` (ImageNet-21k → 1k), **fully fine-tuned** (not frozen).
  The `tf_` variant matters: plain `efficientnetv2_s` loads silently with identical shapes but scores lower.
- Head replaces timm `classifier`: `Linear(1280, 512) → BatchNorm1d → ReLU → Dropout(0.4) → Linear(512, 12)`.
- Checkpoint keys are a plain timm model (`conv_stem.*`, `blocks.*`, `classifier.0/1/4.*`) — the model
  card's loading snippet (`backbone.*` prefix) is wrong. `timm.create_model("hf-hub:...")` does not work
  (no timm config in repo). Our adapter: `src/armocromia/external.py`.
- Class order: alphabetical English (`autumn_deep, autumn_soft, ..., winter_deep`).

### Training (from model card)
- CrossEntropy with label smoothing 0.1; AdamW wd 0.03.
- Discriminative LRs: backbone 1e-5; head 1e-3 during warm-up then 1e-4.
- Progressive unfreezing: head only for 5 epochs → last block → full network from epoch 9.
- ReduceLROnPlateau (factor 0.5, patience 3) on val loss; up to 200 epochs, early stop after 12;
  checkpoint = best **val loss** (so they did carve a validation split from train).
- Batch 32, `WeightedRandomSampler` for class balance.
- **Color-safe augmentation**: RandomResizedCrop(224, scale 0.9–1.0, ratio 0.9–1.1), h-flip,
  rotation 10°, perspective 0.1 @ p=0.3, and repainting black masked pixels with a random flat color.
  No color jitter on the face.
- 224×224, ImageNet normalisation (backbone native is 300×300, mean/std 0.5 — card says this costs accuracy).

### Results
| | Sub-type acc | Top-3 | Season (collapsed) acc | Top-2 |
|---|---|---|---|---|
| Model card claim | 0.290 | 0.645 | 0.523 | – |
| **Measured by us** (our test split, Resize 224) | 0.281 | 0.616 | 0.532 | 0.825 |
| Measured by us on train split | 0.499 | 0.811 | 0.641 | 0.888 |

Card's per-class top-1: best winter_deep 48.7%, autumn_warm 48.7%, spring_light 42.2%;
worst spring_bright 4.6%, summer_soft 9.5%, spring_warm 12.3%.

Card's error analysis:
- 32.9% of errors keep the right season and miss only the sub-type.
- Top confusions: autumn_deep ↔ winter_deep (63), winter_cool ↔ winter_deep (52),
  spring_light ↔ summer_light (31), spring_warm → autumn_warm (19).
- Mean softmax confidence 34.6% when correct vs 29.7% when wrong → poorly separated, use top-3.

Takeaway: end-to-end fine-tuning of a stronger ImageNet backbone did **not** beat the paper's frozen
FaRL baseline (except season top-2). The task ceiling is limited by label ambiguity and ~300 images/class.

---

## 4. What we found inspecting the released data

- `annotations.csv`: 4,920 rows; columns `class, sub_class, partition, celeba, path_rgb_original,
  path_rgb_masked, path_mask`. CRLF line endings; some filenames contain spaces and commas
  (`"Felicity Jones, 4.png"`) → always use a CSV parser.
- Splits: train 4,008 / test 912. **No validation split.**
- **Test is 100% CelebA.** All 1,939 Pivotal (social-media) images are in train. Test scores say
  nothing about in-the-wild photos.
- Season counts: autunno 1,305, inverno 1,305, primavera 1,181, estate 1,129.
  Sub-types: 329–557 each (autumn deep 557 largest; summer cool / winter bright 329 smallest).
- Image formats:
  - CelebA: originals 1024×1024 (CelebA-HQ), RGB-M and masks 512×512 → masks likely CelebAMask-HQ.
  - Pivotal: originals already tight face crops of varying size; RGB-M and mask same size as original;
    masks from Facer.
  - → **two mask sources**; inference can only use Facer.
- Masks keep face skin, hair, brows, eyes, nose, mouth (sometimes ears); background, neck and clothes are black.
- `original_images_facer_masks` archive: `ORIGINAL_RGB_NOT_PROCESSED` (same 4,920 images, PNG, unprocessed)
  and `facer_masks` (12 per-part masks — background, face, skin, hair, nose, mouth, l/r eye, l/r brow,
  u/l lip — for the 1,939 Pivotal **train** images only). Not extracted yet.

---

## 5. Our setup so far (v0 = paper-faithful baseline)

- Code: `src/armocromia/`, config `configs/baseline.yaml`, sweep `scripts/run_baseline.sh`.
- Choices where the paper is silent: Resize 256 → RandomCrop/CenterCrop 224; scheduler stepped per
  epoch (T_0=10); FaRL feature = 512-d CLIP image embedding; weighted P/R/F1.
- Saves `last.pt` (unbiased) and `best.pt` (best-on-test, paper-style, optimistic).
- Inference preprocessing: Facer `retinaface/mobilenet` + `farl/lapa/448`, keep all non-background
  labels, crop to mask bbox + 5% margin.
- Speed on Apple Silicon (MPS): ~35 s/epoch with ResNeXt50 → ~30 min per 50-epoch run.
- Smoke test: ResNeXt50 season, 1 epoch → acc 0.450, top-2 0.759.

---

## 6. Model sizes (parameter counts)

Neither the paper nor its repo gives parameter counts; these were computed from the architectures
(open_clip `ViT-B-16-quickgelu` image tower, torchvision `resnext50_32x4d`, the HF checkpoint itself).

| Model | Backbone params | Trainable head | Feature dim | Trained |
|---|---|---|---|---|
| FaRL16 / FaRL64 (paper) | 86,192,640 (ViT-B/16 image tower) | 132,356 (4-cl) / 134,412 (12-cl) | 512 | head only (~0.15%) |
| ResNeXt50 (paper) | 22,979,904 | 2,102,276 (4-cl) / 2,110,476 (12-cl) | 2048 | head only (~8%) |
| HF EffNetV2-S (menes000) | 20,177,488 | 663,052 (incl. BatchNorm) | 1280 | everything (20,840,540) |

- FaRL head size assumes the 512-d projected CLIP embedding (our choice). With the 768-d
  pre-projection feature it would be ~296K.
- FaRL16 and FaRL64 have identical architecture; they differ only in pre-training length.
- The paper's best results come from a ~130K-parameter head on a frozen 86M backbone; the HF model
  fine-tunes all 20.8M parameters and scores slightly lower.

---

## 7. Our experiments

All on the official test split (912 images, 100% CelebA), frozen FaRL64, paper settings unless noted.
With 912 images one point ≈ 9 images; differences under ~1.5 points are noise.

### 7.1 Baseline: FaRL64 season (run `farl64_season_20261206-183416`, 50 epochs)

| | Acc | F1 | Top-2 | Train acc |
|---|---|---|---|---|
| Paper | 0.554 | 0.548 | 0.808 | – |
| Ours best-on-test (epoch 3) | 0.559 | 0.551 | 0.836 | 0.634 |
| Ours last (epoch 50) | 0.533 | 0.531 | 0.827 | 0.882 |

- Reproduces the paper, including its confusion matrix (Winter correct 207 vs paper 193;
  Autumn→Winter 77 vs 80; Summer→Spring 52 vs 59; Spring→Summer 46 vs 44).
- Test accuracy peaks at epoch 3; the head then overfits (train loss 1.19 → 0.48, train acc 88%).
  The paper's 0.554 is most likely an early best-on-test checkpoint.

Per season (last.pt):

| Season | n | Recall | Precision | F1 | Top-2 | Main confusion |
|---|---|---|---|---|---|---|
| Winter | 264 | 0.689 | 0.632 | 0.659 | 0.886 | Autumn 52 |
| Autumn | 259 | 0.494 | 0.545 | 0.518 | 0.788 | Winter 66, Spring 43 |
| Spring | 203 | 0.478 | 0.462 | 0.470 | 0.833 | Summer 59, Autumn 30 |
| Summer | 186 | 0.425 | 0.441 | 0.433 | 0.790 | Spring 59, Autumn 25 |

- Best-on-test model over-predicts Winter (337 predictions for 264 true).
- Mean top probability 0.71 when correct vs 0.62 when wrong → poorly calibrated, show top-2.
- Decomposed via Table 1 (season = temperature × value):
  **value (light/deep) 79% correct, temperature (warm/cool) 66–70%**. The two big confusions
  (Autumn↔Winter, Spring↔Summer) share value and differ in temperature → undertone is the hard part.

### 7.2 User-supplied temperature (gold/silver test)

Idea: the user answers gold (warm) vs silver (cool); the model only needs light vs deep.
Simulated from ground-truth labels (`armocromia temperature-experiment`), with 0–30% wrong answers.

| Model | No temp | Correct temp | 10% wrong | 20% wrong | 30% wrong |
|---|---|---|---|---|---|
| Season model, restricted to the 2 matching seasons | 0.533 | **0.798** | 0.719 | 0.638 | 0.559 |
| Dedicated light/deep model, best (epoch 12) | – | 0.796 | 0.717 | 0.636 | 0.558 |
| Dedicated light/deep model, last (epoch 50) | – | 0.782 | 0.704 | 0.625 | 0.548 |

Per-season recall with correct temperature (season model): Autumn 0.74, Summer 0.80, Winter 0.88, Spring 0.77.

- Knowing temperature lifts season accuracy **53% → 80%**. Each 10% of wrong user answers costs ~8 points;
  at ~30% wrong it is no better than not asking.
- A dedicated light/deep model (`--task value`, run `farl64_value_20261206-204032`) gives **no gain** over
  restricting the season model → one season model is enough.
- New bottleneck: light/deep accuracy ≈ 80% with frozen FaRL features. Remaining errors are within a
  temperature: Autumn↔Spring (warm, 112 errors) > Winter↔Summer (cool, 70).
- Caveat: "temperature" here is the annotators' label; real users' gold/silver answers may differ.

### 7.3 Explicit CIELAB lightness/color features for light vs deep

`armocromia lightness-experiment` (`src/armocromia/lightness.py`). 25 features computed on the merged
face/hair mask of each RGB-M image (`color_features.py`): L* percentiles (p5–p95), mean, std,
contrast p90–p10, fraction of pixels with L* < 25 / < 40 / > 70, a*/b*/chroma/hue statistics, and
a*/b*/chroma of the brightest half (≈ skin). Classifiers on cached features (no augmentation),
logistic regression with C chosen by 5-fold CV on train only → no test peeking.
FaRL embeddings cached in `runs/cache/`.

| Features | Light/deep acc (= season acc with correct temp) | Warm faces | Cool faces | Train acc | 4-season acc, no temp |
|---|---|---|---|---|---|
| LAB only (25 numbers), logreg | 0.734 | 0.658 | 0.811 | 0.728 | 0.525 |
| LAB only, gradient boosting | 0.739 | 0.684 | 0.796 | 0.981 | – |
| FaRL64 only, logreg | 0.783 | 0.745 | 0.822 | 0.852 | 0.544 |
| **FaRL64 + LAB, logreg** | **0.805** | 0.760 | 0.851 | 0.854 | 0.556 |
| *ref: FaRL64 value head, last / best-on-test (7.2)* | *0.782 / 0.796* | | | | |
| *ref: season head restricted by temp (7.2)* | *0.798* | | | | |

- Adding LAB to FaRL: +2.2 points on the same classifier, fixes 29 test images, breaks 9
  (McNemar p = 0.002) → a real gain. Versus the honest trained head (0.782) it is also better; versus
  best-on-test numbers (0.796–0.798) it is level-to-slightly-better without peeking at test.
- 25 color numbers alone get 73% light/deep and **52.5% on 4 seasons — almost FaRL's 54.4%** from 512
  learned dimensions. Overall lightness carries a lot of the signal.
- Best single features: L* mean 0.740, fraction L* < 40 0.734, L* median 0.721.
- Warm faces are consistently harder (0.66–0.76) than cool faces (0.80–0.85) for every feature set:
  warm light vs warm deep (Spring vs Autumn) is the weak spot.
- Limitation: the merged mask mixes hair and skin, so "skin lightness" and "hair lightness" and their
  contrast are only approximated by percentiles. Per-part masks (Facer parsing on all 4,920 images)
  should give cleaner skin/hair/eye features.

---

## 8. Ideas carried forward

From the paper, the HF model and our data inspection:

1. Validation split from train, grouped by identity; report CelebA vs Pivotal-style test separately.
2. Re-run Facer on all 4,920 originals so train masks match inference masks.
3. Drop or reduce color jitter on the face (HF model's color-safe augmentation); try random background fill.
4. Single 12-way model, season = sum of sub-type probabilities; hierarchical / ordinal losses.
5. Fine-tune the last FaRL blocks (HF model shows full fine-tuning alone isn't enough, but with a
   face-specific backbone it may be).
6. Class balancing (weighted sampler) and label smoothing for the noisy, single-annotator labels.
7. Explicit color features: merged-mask LAB stats tried (7.3, +2 pts light/deep); next is per-part
   skin / hair / eyes / brows statistics from Facer parsing.
8. Cache frozen-backbone embeddings to make head experiments take seconds (done: `embeddings.py`).
9. Present top-k (top-2 season / top-3 sub-type) in the product — top-1 is unreliable for every approach so far.
