# Transfer Learning for Autism Spectrum Disorder Detection from Facial Images

This project compares transfer-learning strategies for binary ASD classification (Autistic vs. Non-Autistic) from children's facial photographs. It tests four pretrained backbones:

| Backbone | Pretraining | Script |
|---|---|---|
| ConvNeXtV2 Tiny (`convnextv2_tiny.fcmae_ft_in22k_in1k`) | FCMAE + ImageNet-22k/1k | `train_ConvNeXt.py` |
| InceptionResNetV1 (facenet-pytorch) | VGGFace2 (3.31M face images) | `train_VGGFace2.py`, `train_VGGFace2_linear.py` |
| EVA-02 Small (`eva02_small_patch14_224.mim_in22k`) | Masked image modeling, ImageNet-22k | `train_EVA02.py` |
| DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) | Self-supervised, LVD-142M | `train_DINOv2.py` |

EVA-02 and DINOv2 are each run twice: once with full fine-tuning and once as a linear probe (frozen backbone). Grad-CAM and occlusion sensitivity are then used to see which facial regions the best model (VGGFace2) relies on.

The full write-up is in the final report: [AML___Final_Project.pdf](AML___Final_Project.pdf).

---

## 1. Setup

### Environment

All dependencies are listed in [dependencies.yml](dependencies.yml). The conda environment is named `cnn`:

```bash
conda env create -f dependencies.yml
conda activate cnn
```

Main packages: Python 3.12, PyTorch 2.2.2, torchvision 0.17.2, timm, facenet-pytorch, grad-cam, umap-learn, scikit-learn and matplotlib.

> `facenet-pytorch==2.6.0` requires `torch<2.3` and `pillow<10.3`. Keep the pinned versions; upgrading torch or pillow on their own will break the install.

Training picks the device automatically, in the order CUDA → Apple MPS → CPU. The reported results were produced on Apple MPS.

Pretrained weights are downloaded automatically on first run: from the Hugging Face Hub for timm models, and from the facenet-pytorch release for VGGFace2.

### Project layout

```
.
├── data/
│   ├── train/            # Autistic.<id>.jpg, Non_Autistic.<id>.jpg (+ *_mirror.jpg)
│   ├── dev/              # carved from train by split_dev.py (+ *_mirror.jpg)
│   └── test/             # held-out test set, never mirrored
├── split_dev.py          # train → train/dev split
├── preprocess.py         # horizontal-mirror augmentation
├── train_ConvNeXt.py
├── train_VGGFace2.py
├── train_VGGFace2_linear.py
├── train_EVA02.py
├── train_DINOv2.py
├── analyze_gradcam.py
├── analyze_occlusion.py
├── figures/
│   └── confusion_matrices/   # test-set confusion matrices shown in Results
├── dependencies.yml
└── AML___Final_Project.pdf   # final report
```

`data/` is not included in the repository; see [Getting the data](#22-getting-the-data).

---

## 2. Data preparation

### 2.1 Dataset

The data is the **Kaggle ASD children's facial image dataset** ("Autism Image Data"). It is balanced between the two classes and contains children aged 2–14.

> **Availability:** the dataset was downloaded in 2024 from https://www.kaggle.com/datasets/cihan063/autism-image-data. The author has since deleted it, because they did not have the required permission to use these pictures in a dataset, and it can no longer be found at that link. The images are therefore not distributed with this repository.

Images are stored **flat**, with the class encoded as a filename prefix, which is how the loaders (`FlatImageDataset`) read labels:

```
Autistic.0.jpg
Autistic.1.jpg
...
Non_Autistic.0.jpg
...
```

Put the original Kaggle training images in `data/train/` and the test images in `data/test/`.

### 2.2 Getting the data

The images are **not** in this repository, because the original dataset was withdrawn for lacking permission to use the children's photos. There are two ways to run the project:

- **Original dataset, on request.** The copy used in this study is available from the author on request, for research purposes only, and must not be redistributed.
- **Any dataset in the same layout.** The scripts do not depend on this particular dataset. Any two-class set of images will work if it follows the layout below. If your class names differ, change `CLASSES` in the training scripts.

```
data/
├── train/   Autistic.<id>.jpg, Non_Autistic.<id>.jpg, ...
└── test/    Autistic.<id>.jpg, Non_Autistic.<id>.jpg, ...
```

Then run `split_dev.py` (section 2.3) to create `data/dev/`. Mirroring (section 2.4) runs automatically when you start any training script.

### 2.3 Train / dev / test split (`split_dev.py`)

`split_dev.py` moves a random 10% of each class from `data/train/` into a new `data/dev/` folder. The settings are `SEED = 42` and `DEV_RATIO = 0.1`, and sampling is stratified per class.

```bash
python split_dev.py
```

- Set `DRY_RUN = True` at the top of the script to preview the moves without changing any files.
- The script exits without doing anything if `data/dev/` already exists and is non-empty, so it cannot split the data twice.

Resulting split of **original** images (2,840 in total):

| Split | Autistic | Non-Autistic | Total |
|---|---|---|---|
| train | 1,143 | 1,143 | 2,286 |
| dev   | 127   | 127   | 254   |
| test  | 150   | 150   | 300   |

### 2.4 Mirror augmentation (`preprocess.py`)

Every image in `train/` and `dev/` gets a horizontally flipped copy saved next to it as `<name>_mirror.jpg`. The test set is **not** mirrored.

```bash
python preprocess.py
```

- This doubles train + dev from 2,540 to **5,080** images and keeps the classes balanced.
- The script is idempotent: originals that already have a mirror are skipped, and files that already contain `_mirror` are never flipped again.
- Every training script calls `mirror_splits()` at startup, so running this step by hand is optional.

After mirroring: `train/` has 4,572 images, `dev/` has 508 and `test/` has 300.

### 2.5 Input preprocessing (inside the training scripts)

All models use the same steps, applied when images are loaded:

1. **PadToSquare**: zero-pad the shorter side so the face is not distorted.
2. **Resize**: to 224×224, or 160×160 for InceptionResNetV1/VGGFace2.
3. **Normalize**: with the statistics each backbone was pretrained on:
   - ConvNeXtV2, DINOv2: ImageNet mean/std `[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]`
   - EVA-02: CLIP mean/std `[0.4815, 0.4578, 0.4082] / [0.2686, 0.2613, 0.2758]`
   - VGGFace2: `[0.5, 0.5, 0.5] / [0.5, 0.5, 0.5]` (input in [-1, 1])

To see a random sample of the images, use `visualize_dataset.ipynb`, which writes `dataset_sample.png`. The notebook is not in the repository, because its saved outputs show dataset images.

---

## 3. Training the models

Shared configuration: AdamW, cosine-annealing LR schedule, batch size 32, 10 epochs, seed 42, cross-entropy loss.

Unless noted otherwise, each script trains on **train + dev combined** (originals + mirrors) and evaluates once on the held-out **test** set. Each script writes the following files to the project root:

- `<model>_accuracy.png`: training accuracy per epoch
- `<model>_confusion_matrix.png`: confusion matrix on the test set
- `<model>_*.pth`: the trained `state_dict`
- per-class precision, recall and F1, printed to the console

| Experiment | Command | LR | Checkpoint |
|---|---|---|---|
| ConvNeXtV2, full fine-tune | `python train_ConvNeXt.py` | 3e-4 | `convnextv2_finetuned.pth` |
| VGGFace2 (InceptionResNetV1), full fine-tune | `python train_VGGFace2.py` | 1e-4 | `vggface2_finetuned.pth` |
| VGGFace2, linear head only | `python train_VGGFace2_linear.py` | 1e-3 | `vggface2_linear_finetuned.pth` |
| EVA-02, full fine-tune / linear probe | `python train_EVA02.py` | 3e-4 | `eva02_finetuned.pth` / `eva02_linear_probe.pth` |
| DINOv2, full fine-tune / linear probe | `python train_DINOv2.py` | 3e-4 | `dinov2_finetuned.pth` / `dinov2_linear_probe.pth` |

### Switching between full fine-tuning and linear probing (EVA-02, DINOv2)

Both scripts have a flag near the top:

```python
LINEAR_PROBE = True   # True  → freeze backbone, train only the classifier head
                      # False → full fine-tuning of all parameters
```

The checkpoint and plot names change with the flag (`*_linear_probe.*` vs `*_finetuned.*` / `<model>_*.png`). To reproduce both rows of the results table, run each script once with each setting.

### VGGFace2 linear-head variant

`train_VGGFace2_linear.py` freezes the whole InceptionResNetV1 and trains only the `logits` layer. Unlike the other scripts, it trains on `train/` only and uses `dev/` as a validation set. It reports dev accuracy each epoch and plots it next to training accuracy. This variant is not part of the results table below.

---

## 4. Interpretability analysis

Both analysis scripts load **`vggface2_finetuned.pth`**, so run `python train_VGGFace2.py` first. They reuse the dataset and transform definitions from `train_VGGFace2.py`, and both run on the 300 test images.

### 4.1 Grad-CAM (`analyze_gradcam.py`)

```bash
python analyze_gradcam.py
```

The script runs in three stages:

1. **Grad-CAM heatmaps** for the predicted class, computed at the last Inception-ResNet block (`block8`).
2. **Patch extraction**: a bounding-box crop of the high-activation region, defined as pixels above the 70th percentile (`HEAT_PERCENTILE`).
3. **Frequency and cluster analysis**:
   - an average heatmap per class (which face region the model attends to)
   - UMAP of the 512-d penultimate face embeddings (`last_bn`)
   - K-Means clustering of the embeddings (`N_CLUSTERS = 6`), with one mosaic and one average heatmap per cluster
   - a printed cluster-composition report: class mix and accuracy for each cluster

Outputs go to `gradcam_analysis/`:

```
gradcam_analysis/
├── overlays/                  # per-image Grad-CAM overlays
├── patches/                   # per-image high-activation crops
├── avg_heatmaps_by_class.png
├── umap_clusters.png
├── cluster_<k>_mosaic.png     # k = 0..5
└── cluster_avg_heatmaps.png
```

### 4.2 Occlusion sensitivity (`analyze_occlusion.py`)

```bash
python analyze_occlusion.py
```

For each test image, a 20×20 gray patch is slid over the 160×160 input with stride 10. That gives 15×15 = 225 occluded variants per image. The importance of each position is the drop in the predicted class's confidence when that position is covered. The top-3 positions per image are highlighted.

Settings that can be changed at the top of the script: `PATCH_SIZE`, `STRIDE`, `TOP_K`, and `OCC_BATCH` (the forward-pass batch size).

Outputs go to `occlusion_analysis/`:

```
occlusion_analysis/
├── per_image/                     # original with top-3 outlines + the 3 ranked crops
├── avg_drop_by_class.png          # mean 15×15 sensitivity map per class
├── top_position_frequency.png     # how often each position is in the top-3, per class
├── top_patches_Autistic.png       # most important patch from every Autistic image
└── top_patches_Non_Autistic.png   # same for Non-Autistic
```

---

## 5. Results

All results are on the held-out test set (300 images, 150 per class), from the final report ([AML___Final_Project.pdf](AML___Final_Project.pdf)). Precision, recall and F1 are macro-averaged. FT = full fine-tuning; LP = linear probe (frozen backbone). Training times were measured on Apple MPS.

| Model | Regime | Accuracy | Precision | Recall | F1 | Train time |
|---|---|---|---|---|---|---|
| ConvNeXtV2 | FT | 0.657 | 0.660 | 0.657 | 0.655 | 115m 45s |
| EVA-02 | FT | 0.777 | 0.777 | 0.777 | 0.777 | 23m 00s |
| DINOv2 | FT | 0.730 | 0.737 | 0.730 | 0.728 | 12m 00s |
| EVA-02 | LP | 0.817 | 0.817 | 0.817 | 0.817 | 11m 55s |
| DINOv2 | LP | 0.870 | 0.870 | 0.870 | 0.870 | 9m 52s |
| **VGGFace2 (InceptionResNetV1)** | **FT** | **0.910** | **0.910** | **0.910** | **0.910** | **11m 33s** |

**Per-class results for the best model (VGGFace2, FT):**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Autistic | 0.9184 | 0.9000 | 0.9091 |
| Non-Autistic | 0.9020 | 0.9200 | 0.9109 |
| Macro avg | 0.9102 | 0.9100 | 0.9100 |

**Full fine-tuning vs. linear probe (self-supervised ViTs), accuracy:**

| Model | FT | LP | Δ (LP − FT) |
|---|---|---|---|
| EVA-02 | 0.777 | 0.817 | +0.040 |
| DINOv2 | 0.730 | 0.870 | +0.140 |

**Confusion matrices (test set, rows = true label, columns = predicted label):**

| ConvNeXtV2 (FT) | EVA-02 (FT) | DINOv2 (FT) |
|---|---|---|
| ![ConvNeXtV2 FT](figures/confusion_matrices/convnextv2_confusion_matrix.png) | ![EVA-02 FT](figures/confusion_matrices/eva02_confusion_matrix.png) | ![DINOv2 FT](figures/confusion_matrices/dinov2_confusion_matrix.png) |
| **EVA-02 (LP)** | **DINOv2 (LP)** | **VGGFace2 (FT)** |
| ![EVA-02 LP](figures/confusion_matrices/eva02_linear_probe_confusion_matrix.png) | ![DINOv2 LP](figures/confusion_matrices/dinov2_linear_probe_confusion_matrix.png) | ![VGGFace2 FT](figures/confusion_matrices/vggface2_confusion_matrix.png) |

**Findings:**
- Face-specific pretraining (VGGFace2) gives the best accuracy and is among the fastest to train.
- For both self-supervised ViTs, linear probing beats full fine-tuning on this small dataset. DINOv2 gains 14 accuracy points.
