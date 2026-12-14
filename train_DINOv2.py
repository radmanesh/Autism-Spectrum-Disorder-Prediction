"""
train_DINOv2.py

1. Mirrors images in train/ and dev/ (idempotent, skips existing mirrors).
2. Linear-probes DINOv2 Small (ViT-S/14, pretrained on LVD-142M) for binary classification.
3. Reports per-class precision, recall, F1, confusion matrix, and accuracy over epochs.
"""

import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
from tqdm import tqdm
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from preprocess import mirror_splits

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_DIR   = Path(__file__).parent / "data"
TRAIN_DIR  = DATA_DIR / "train"
DEV_DIR    = DATA_DIR / "dev"
TEST_DIR   = DATA_DIR / "test"

CLASSES    = ["Autistic", "Non_Autistic"]  # index 0, 1
MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
# DINOv2 native resolution is 518×518 (patch 14); timm interpolates positional
# embeddings so 224×224 works and is much faster on CPU/MPS.
IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS     = 10
LR         = 3e-4
SEED       = 42
LINEAR_PROBE = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── Dataset ────────────────────────────────────────────────────────────────────
class FlatImageDataset(Dataset):
    """Flat directory where filenames start with the class name (e.g. Autistic.0.jpg)."""

    def __init__(self, directories: list[Path], transform=None):
        self.transform = transform
        label_map = {cls: idx for idx, cls in enumerate(CLASSES)}
        self.samples: list[tuple[Path, int]] = []

        for directory in directories:
            for f in sorted(directory.iterdir()):
                if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                label = next((label_map[cls] for cls in CLASSES if f.name.startswith(cls + ".")), None)
                if label is not None:
                    self.samples.append((f, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ── Transforms ─────────────────────────────────────────────────────────────────
_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]


class PadToSquare:
    """Pad the shorter side with zeros so the image becomes square before resizing."""
    def __call__(self, img):
        w, h = img.size
        diff = abs(w - h)
        half, remainder = divmod(diff, 2)
        padding = (half, 0, half + remainder, 0) if w < h else (0, half, 0, half + remainder)
        return transforms.functional.pad(img, padding, fill=0)


train_transform = transforms.Compose([
    PadToSquare(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])

test_transform = transforms.Compose([
    PadToSquare(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])


# ── Training summary ───────────────────────────────────────────────────────────
def print_training_summary(model, train_ds, test_ds) -> None:
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params    = total_params - trainable_params
    steps_per_epoch  = (len(train_ds) + BATCH_SIZE - 1) // BATCH_SIZE

    print("\n" + "═" * 52)
    print("  Training Configuration")
    print("═" * 52)
    print(f"  Model            : {MODEL_NAME}")
    print(f"  Device           : {DEVICE}")
    print(f"  Image size       : {IMG_SIZE}×{IMG_SIZE}")
    print(f"  Batch size       : {BATCH_SIZE}")
    print(f"  Epochs           : {EPOCHS}")
    print(f"  Learning rate    : {LR}")
    print(f"  Training mode    : {'Linear probe' if LINEAR_PROBE else 'Full fine-tune'}")
    print(f"  Optimizer        : AdamW  (trainable params only, weight_decay=0.05)")
    print(f"  Scheduler        : CosineAnnealingLR")
    print("─" * 52)
    print(f"  Train+Dev images : {len(train_ds):,}  ({steps_per_epoch} batches/epoch)")
    print(f"  Test images      : {len(test_ds):,}")
    print("─" * 52)
    print(f"  Total params     : {total_params:,}")
    print(f"  Trainable params : {trainable_params:,}")
    print(f"  Frozen params    : {frozen_params:,}")
    print("═" * 52 + "\n")


# ── Linear probing ─────────────────────────────────────────────────────────────
def configure_linear_probe(model: nn.Module) -> nn.Module:
    """Freeze the DINOv2 backbone and leave only the classifier head trainable."""
    for param in model.parameters():
        param.requires_grad = False

    classifier = model.get_classifier()
    if isinstance(classifier, nn.Module):
        for param in classifier.parameters():
            param.requires_grad = True
    else:
        raise RuntimeError("Could not locate a classifier head to train.")

    return classifier


# ── Train / Eval loops ─────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, epoch: int, classifier=None):
    if classifier is None:
        model.train()
    else:
        model.eval()
        classifier.train()
    total_loss, correct, total = 0.0, 0, 0

    bar = tqdm(loader, desc=f"Epoch {epoch:02d}/{EPOCHS}", unit="batch",
               ncols=80, leave=False)
    t0 = time.perf_counter()

    for imgs, labels in bar:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)

        bar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.4f}")

    elapsed = time.perf_counter() - t0
    return total_loss / total, correct / total, elapsed


@torch.no_grad()
def evaluate(model, loader) -> tuple[list[int], list[int]]:
    model.eval()
    all_labels, all_preds = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        preds = model(imgs).argmax(1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())
    return all_labels, all_preds


# ── Metrics & plots ────────────────────────────────────────────────────────────
def print_metrics(labels: list[int], preds: list[int]) -> None:
    per_class = precision_recall_fscore_support(labels, preds, labels=[0, 1], zero_division=0)
    precision: np.ndarray = np.asarray(per_class[0])
    recall:    np.ndarray = np.asarray(per_class[1])
    f1:        np.ndarray = np.asarray(per_class[2])
    support:   np.ndarray = np.asarray(per_class[3])

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)

    print("\n" + "═" * 58)
    print("  Test Results")
    print("═" * 58)
    print(f"  {'Class':<18} {'Precision':>9} {'Recall':>9} {'F1':>9} {'Support':>9}")
    print("─" * 58)
    for i, cls in enumerate(CLASSES):
        print(f"  {cls:<18} {precision[i]:>9.4f} {recall[i]:>9.4f} {f1[i]:>9.4f} {int(support[i]):>9}")
    print("─" * 58)
    print(f"  {'Macro avg':<18} {float(macro_p):>9.4f} {float(macro_r):>9.4f} {float(macro_f1):>9.4f}")
    print(f"  {'Accuracy':<18} {acc:>9.4f} ({acc * 100:.2f}%)")
    print("═" * 58)


def save_accuracy_plot(train_accs: list[float], out_path: Path) -> None:
    epochs = range(1, len(train_accs) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accs, marker="o", linewidth=2, label="Train accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    suffix = "Linear Probe" if LINEAR_PROBE else "Fine-Tune"
    plt.title(f"Accuracy over Epochs — DINOv2 Small (ViT-S/14) {suffix}")
    plt.xticks(epochs)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Accuracy plot     → {out_path.name}")


def save_confusion_matrix(labels: list[int], preds: list[int], out_path: Path) -> None:
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
    _, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    suffix = "Linear Probe" if LINEAR_PROBE else "Fine-Tune"
    ax.set_title(f"Confusion Matrix — DINOv2 Small (ViT-S/14) {suffix}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix  → {out_path.name}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    set_seed(SEED)

    mirror_splits()

    print("\n── Building datasets ──")
    train_ds = FlatImageDataset([TRAIN_DIR, DEV_DIR], transform=train_transform)
    test_ds  = FlatImageDataset([TEST_DIR],            transform=test_transform)

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True, generator=g)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    print(f"\n── Loading {MODEL_NAME} ──")
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=len(CLASSES),
                              img_size=IMG_SIZE)
    classifier = configure_linear_probe(model) if LINEAR_PROBE else None
    model = model.to(DEVICE)

    print_training_summary(model, train_ds, test_ds)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    print("── Training ──")
    train_accs: list[float] = []
    epoch_times: list[float] = []
    for epoch in range(1, EPOCHS + 1):
        loss, train_acc, elapsed = train_one_epoch(model, train_loader, optimizer, criterion, epoch, classifier)
        scheduler.step()
        train_accs.append(train_acc)
        epoch_times.append(elapsed)

        avg_so_far   = sum(epoch_times) / len(epoch_times)
        remaining    = avg_so_far * (EPOCHS - epoch)
        rem_m, rem_s = divmod(int(remaining), 60)

        print(
            f"  Epoch {epoch:02d}/{EPOCHS}  "
            f"loss={loss:.4f}  acc={train_acc:.4f}  "
            f"time={elapsed:.1f}s  "
            f"ETA={rem_m}m{rem_s:02d}s"
        )

    labels, preds = evaluate(model, test_loader)
    print_metrics(labels, preds)

    out_dir = Path(__file__).parent
    print()
    artifact_prefix = "dinov2_linear_probe" if LINEAR_PROBE else "dinov2"
    save_accuracy_plot(train_accs, out_dir / f"{artifact_prefix}_accuracy.png")
    save_confusion_matrix(labels, preds, out_dir / f"{artifact_prefix}_confusion_matrix.png")

    total_m, total_s = divmod(int(sum(epoch_times)), 60)
    print(f"\n  Total train time  : {total_m}m{total_s:02d}s")

    ckpt = out_dir / ("dinov2_linear_probe.pth" if LINEAR_PROBE else "dinov2_finetuned.pth")
    torch.save(model.state_dict(), ckpt)
    print(f"  Checkpoint saved  → {ckpt.name}")


if __name__ == "__main__":
    main()
