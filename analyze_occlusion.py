"""
analyze_occlusion.py

Occlusion sensitivity analysis for the fine-tuned VGGFace2 model.

For each test image a 20×20 gray patch is slid across the image with stride 10,
producing 15×15 = 225 occluded versions. The drop in predicted-class confidence
at each position reveals which patches the model relies on most.

Outputs
-------
  occlusion_analysis/
    per_image/           one figure per test image:
                           left  — original with top-3 patch outlines
                           right — the three actual image crops ranked by importance
    avg_drop_by_class.png        average sensitivity map per class (standalone grid,
                                  no overlay — just the 15×15 drop values per class)
    top_position_frequency.png   which patch positions are most frequently in the
                                  top-3, shown per class
    top_patches_Autistic.png     mosaic of the single most-important patch from every
                                  Autistic test image
    top_patches_Non_Autistic.png same for Non_Autistic
"""

import sys
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from train_VGGFace2 import FlatImageDataset, PadToSquare, CLASSES, IMG_SIZE, DEVICE, TEST_DIR
from facenet_pytorch import InceptionResnetV1

# ── Config ─────────────────────────────────────────────────────────────────────
CKPT        = Path(__file__).parent / "vggface2_finetuned.pth"
OUT_DIR     = Path(__file__).parent / "occlusion_analysis"
PATCH_SIZE  = 20    # pixels
STRIDE      = 10    # pixels
OCC_BATCH   = 64    # occluded variants per forward pass
TOP_K       = 3     # patches to highlight per image

N_ROWS = (IMG_SIZE - PATCH_SIZE) // STRIDE + 1   # 15
N_COLS = N_ROWS                                    # 15
N_POS  = N_ROWS * N_COLS                           # 225

OUT_DIR.mkdir(exist_ok=True)
(OUT_DIR / "per_image").mkdir(exist_ok=True)

# Gray fill in normalised [-1, 1] space:  (0.5 - 0.5) / 0.5 = 0.0
GRAY_FILL = 0.0

# Colours for top-3 outlines
OUTLINE_COLORS = ["#ff4444", "#ff9900", "#ffdd00"]   # red, orange, yellow

# ── Model ──────────────────────────────────────────────────────────────────────
def load_model() -> InceptionResnetV1:
    model = InceptionResnetV1(pretrained=None, classify=True, num_classes=len(CLASSES))
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=True))
    model.eval().to(DEVICE)
    return model


# ── Image helpers ──────────────────────────────────────────────────────────────
_to_tensor = transforms.Compose([
    PadToSquare(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

def _pil_display(pil_img: Image.Image) -> Image.Image:
    """Pad + resize to IMG_SIZE, return an RGB PIL Image for display."""
    padded = PadToSquare()(pil_img)
    return padded.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


# ── Occlusion sensitivity for one image ───────────────────────────────────────
@torch.no_grad()
def _occlusion_drops(model, inp: torch.Tensor, pred_class: int) -> np.ndarray:
    """
    Returns a (N_ROWS, N_COLS) array of confidence drops.
    Each entry = baseline_prob - prob_with_patch_occluded.
    """
    # Baseline confidence
    logits   = model(inp.to(DEVICE))
    baseline = torch.softmax(logits, dim=1)[0, pred_class].item()

    # Build all occluded variants in one tensor
    variants = []
    for r in range(N_ROWS):
        for c in range(N_COLS):
            occ = inp.clone()
            r0, c0 = r * STRIDE, c * STRIDE
            occ[0, :, r0:r0 + PATCH_SIZE, c0:c0 + PATCH_SIZE] = GRAY_FILL
            variants.append(occ)
    variants = torch.cat(variants, dim=0)   # (N_POS, 3, H, W)

    drops = []
    for i in range(0, N_POS, OCC_BATCH):
        batch  = variants[i : i + OCC_BATCH].to(DEVICE)
        probs  = torch.softmax(model(batch), dim=1)[:, pred_class]
        drops.extend((baseline - probs).cpu().tolist())

    return np.array(drops, dtype=np.float32).reshape(N_ROWS, N_COLS)


# ── Per-image figure: original-with-boxes + top-K crops ───────────────────────
def _save_per_image_figure(
    stem: str,
    display: Image.Image,
    drop_grid: np.ndarray,
    true_label: int,
    pred_label: int,
) -> list[tuple[int, int]]:
    """
    Saves one figure and returns the (r0, c0) pixel coordinates of the top-K patches
    in order of importance (highest drop first).
    """
    flat     = drop_grid.flatten()
    top_idxs = np.argsort(flat)[::-1][:TOP_K]

    # Positions in pixel space
    top_positions = [(i // N_COLS * STRIDE, i % N_COLS * STRIDE) for i in top_idxs]

    # Draw outlines on a copy of the display image
    outlined = display.copy()
    draw     = ImageDraw.Draw(outlined)
    for rank, (r0, c0) in enumerate(top_positions):
        color = OUTLINE_COLORS[rank]
        draw.rectangle(
            [c0, r0, c0 + PATCH_SIZE - 1, r0 + PATCH_SIZE - 1],
            outline=color, width=2,
        )

    # Crop the top-K patches
    patches = [
        display.crop((c0, r0, c0 + PATCH_SIZE, r0 + PATCH_SIZE))
        for r0, c0 in top_positions
    ]

    # Figure layout: original-with-boxes | patch-1 | patch-2 | patch-3
    ncols  = 1 + TOP_K
    fig, axes = plt.subplots(1, ncols, figsize=(ncols * 2.2, 2.6))

    axes[0].imshow(outlined)
    t = CLASSES[true_label][:3]
    p = CLASSES[pred_label][:3]
    color = "limegreen" if true_label == pred_label else "tomato"
    axes[0].set_title(f"T:{t}  P:{p}", fontsize=8, color=color, pad=3)
    axes[0].axis("off")

    for rank, (ax, patch) in enumerate(zip(axes[1:], patches)):
        ax.imshow(patch)
        ax.set_title(f"#{rank+1}  Δ={flat[top_idxs[rank]]:.3f}",
                     fontsize=7, color=OUTLINE_COLORS[rank], pad=3)
        ax.axis("off")

    plt.suptitle(f"{stem}", fontsize=7, y=1.01)
    plt.tight_layout()
    out = OUT_DIR / "per_image" / f"{stem}_occ.png"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    plt.close()

    return top_positions


# ── Main pipeline ──────────────────────────────────────────────────────────────
def run_pipeline(model) -> list[dict]:
    dataset = FlatImageDataset([TEST_DIR], transform=None)
    records = []

    for path, label in tqdm(dataset.samples, desc="Occlusion sensitivity", unit="img"):
        pil_img = Image.open(path).convert("RGB")
        display = _pil_display(pil_img)
        inp     = _to_tensor(pil_img).unsqueeze(0)

        with torch.no_grad():
            pred = int(model(inp.to(DEVICE)).argmax(1).item())

        drop_grid     = _occlusion_drops(model, inp, pred)
        top_positions = _save_per_image_figure(
            path.stem, display, drop_grid, label, pred
        )

        # Collect the best single patch (rank 0) for the class mosaic
        r0, c0 = top_positions[0]
        best_patch = display.crop((c0, r0, c0 + PATCH_SIZE, r0 + PATCH_SIZE))

        records.append({
            "path"         : path,
            "label"        : label,
            "pred"         : pred,
            "drop_grid"    : drop_grid,          # (N_ROWS, N_COLS)
            "top_positions": top_positions,       # list of (r0, c0)
            "best_patch"   : best_patch,          # PIL Image, 20×20
            "display"      : display,
        })

    return records


# ── Average drop map per class ─────────────────────────────────────────────────
def save_avg_drop_by_class(records: list[dict]) -> None:
    splits = {
        "Autistic"     : [r for r in records if r["label"] == 0],
        "Non_Autistic" : [r for r in records if r["label"] == 1],
        "Autistic (correct)"     : [r for r in records if r["label"] == 0 and r["pred"] == 0],
        "Non_Autistic (correct)" : [r for r in records if r["label"] == 1 and r["pred"] == 1],
    }

    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, (title, recs) in zip(axes.flat, splits.items()):
        if not recs:
            ax.axis("off")
            continue
        avg = np.mean([r["drop_grid"] for r in recs], axis=0)
        im  = ax.imshow(avg, cmap="RdYlGn_r", interpolation="nearest")
        ax.set_title(f"{title}  (n={len(recs)})", fontsize=10)
        # Annotate grid with numeric drop values
        for r in range(N_ROWS):
            for c in range(N_COLS):
                ax.text(c, r, f"{avg[r, c]:.2f}", ha="center", va="center",
                        fontsize=4, color="black")
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="avg Δconf")

    plt.suptitle(
        f"Average Occlusion Sensitivity Map  ({N_ROWS}×{N_COLS} grid, "
        f"patch {PATCH_SIZE}px, stride {STRIDE}px)",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    out = OUT_DIR / "avg_drop_by_class.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Avg drop maps     → {out.name}")


# ── Top-position frequency map per class ──────────────────────────────────────
def save_top_position_frequency(records: list[dict]) -> None:
    """
    For each class, count how many images have each grid position in their top-K.
    Shows which face region is most *consistently* important across the class.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, (cls_idx, cls_name) in zip(axes, enumerate(CLASSES)):
        recs = [r for r in records if r["label"] == cls_idx]
        freq = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        for rec in recs:
            for r0, c0 in rec["top_positions"]:
                ri, ci = r0 // STRIDE, c0 // STRIDE
                freq[ri, ci] += 1
        freq /= max(len(recs), 1)   # fraction of images where this position is top-K

        im = ax.imshow(freq, cmap="hot", vmin=0, interpolation="nearest")
        ax.set_title(f"{cls_name}  (n={len(recs)})", fontsize=11)

        # Mark the single hottest position
        peak = np.unravel_index(freq.argmax(), freq.shape)
        ax.add_patch(mpatches.Rectangle(
            (peak[1] - 0.5, peak[0] - 0.5), 1, 1,
            linewidth=2, edgecolor="cyan", facecolor="none",
        ))
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="fraction of images")

    plt.suptitle(
        f"Patch-position Frequency in Top-{TOP_K} (per class)\n"
        f"Cyan box = most common position",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    out = OUT_DIR / "top_position_frequency.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Position freq map → {out.name}")


# ── Class patch mosaic ─────────────────────────────────────────────────────────
def save_class_patch_mosaics(records: list[dict]) -> None:
    """
    Grid of the single most-important patch from every image in the class.
    Each cell is 20×20 px, scaled up 4× for visibility.
    """
    SCALE = 4   # display each 20px patch as 80px
    NCOLS = 15

    for cls_idx, cls_name in enumerate(CLASSES):
        recs   = [r for r in records if r["label"] == cls_idx]
        n      = len(recs)
        nrows  = (n + NCOLS - 1) // NCOLS

        fig, axes = plt.subplots(nrows, NCOLS,
                                  figsize=(NCOLS * SCALE / 10, nrows * SCALE / 10 + 0.8))
        axes = np.array(axes).reshape(-1) if n > 1 else np.array([axes])

        for ax, rec in zip(axes, recs):
            # Scale up 20px patch for readability
            patch_up = rec["best_patch"].resize(
                (PATCH_SIZE * SCALE, PATCH_SIZE * SCALE), Image.NEAREST
            )
            ax.imshow(patch_up)
            correct = rec["label"] == rec["pred"]
            for spine in ax.spines.values():
                spine.set_edgecolor("limegreen" if correct else "tomato")
                spine.set_linewidth(1.5)
            ax.set_xticks([]); ax.set_yticks([])

        for ax in axes[n:]:
            ax.axis("off")

        plt.suptitle(
            f"Most-important patch per image — {cls_name}  (n={n})\n"
            f"Border: green=correct, red=misclassified",
            fontsize=8, fontweight="bold",
        )
        plt.tight_layout()
        out = OUT_DIR / f"top_patches_{cls_name}.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  Patch mosaic      → {out.name}")


# ── Summary report ─────────────────────────────────────────────────────────────
def print_report(records: list[dict]) -> None:
    print("\n" + "═" * 56)
    print("  Occlusion Sensitivity — Summary")
    print("═" * 56)
    for cls_idx, cls_name in enumerate(CLASSES):
        recs = [r for r in records if r["label"] == cls_idx]
        # Most common top-1 position
        pos_count: dict[tuple, int] = {}
        for rec in recs:
            p = rec["top_positions"][0]
            pos_count[p] = pos_count.get(p, 0) + 1
        top_pos, top_cnt = max(pos_count.items(), key=lambda x: x[1])
        avg_drop = np.mean([r["drop_grid"].max() for r in recs])
        print(f"\n  {cls_name}  (n={len(recs)})")
        print(f"    Avg max drop        : {avg_drop:.4f}")
        print(f"    Most common top pos : row={top_pos[0]}px col={top_pos[1]}px "
              f"({top_cnt}/{len(recs)} images)")
    print("\n" + "═" * 56)


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    print("\n── Loading fine-tuned VGGFace2 checkpoint ──")
    model = load_model()

    print(f"── Occlusion sensitivity  "
          f"(patch={PATCH_SIZE}px, stride={STRIDE}px, {N_POS} positions/image) ──")
    records = run_pipeline(model)

    print("── Average drop maps by class ──")
    save_avg_drop_by_class(records)

    print("── Top-position frequency maps ──")
    save_top_position_frequency(records)

    print("── Class patch mosaics ──")
    save_class_patch_mosaics(records)

    print_report(records)

    print(f"\n  All outputs → {OUT_DIR}/")


if __name__ == "__main__":
    main()
