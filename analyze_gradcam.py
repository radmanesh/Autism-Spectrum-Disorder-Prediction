"""
analyze_gradcam.py

Three-stage interpretability pipeline for the fine-tuned VGGFace2 model:
  Stage 1 — GradCAM heatmaps (target: block8) on the full test set
  Stage 2 — Patch extraction: bounding-box crop of highest-activation region
  Stage 3 — Frequency analysis:
             • average heatmaps per class (shows most-attended face region)
             • UMAP of 512-d penultimate embeddings
             • K-Means clustering + per-cluster mosaics + heatmaps
             • cluster composition report
"""

import sys
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from pathlib import Path

import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from facenet_pytorch import InceptionResnetV1
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import umap

sys.path.insert(0, str(Path(__file__).parent))
from train_VGGFace2 import FlatImageDataset, PadToSquare, CLASSES, IMG_SIZE, DEVICE, TEST_DIR

# ── Config ─────────────────────────────────────────────────────────────────────
CKPT          = Path(__file__).parent / "vggface2_finetuned.pth"
OUT_DIR       = Path(__file__).parent / "gradcam_analysis"
N_CLUSTERS    = 6
HEAT_PERCENTILE = 70   # pixels above this percentile define the high-activation patch

OUT_DIR.mkdir(exist_ok=True)
(OUT_DIR / "overlays").mkdir(exist_ok=True)
(OUT_DIR / "patches").mkdir(exist_ok=True)


# ── Model ──────────────────────────────────────────────────────────────────────
def load_model() -> InceptionResnetV1:
    model = InceptionResnetV1(pretrained=None, classify=True, num_classes=len(CLASSES))
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=True))
    model.eval().to(DEVICE)
    return model


# ── Embedding hook (last_bn → 512-d face embedding) ───────────────────────────
class _EmbeddingHook:
    def __init__(self, model):
        self.value = None
        model.last_bn.register_forward_hook(self._hook)

    def _hook(self, _module, _input, output):
        self.value = output.detach().cpu()


# ── Image preprocessing helpers ────────────────────────────────────────────────
_to_tensor = transforms.Compose([
    PadToSquare(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

def _pil_to_display_np(pil_img: Image.Image) -> np.ndarray:
    """Pad + resize to IMG_SIZE, return float32 H×W×3 in [0, 1]."""
    padded  = PadToSquare()(pil_img)
    resized = padded.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.array(resized, dtype=np.float32) / 255.0


def _extract_patch(grayscale_cam: np.ndarray, display_img: Image.Image) -> Image.Image:
    """Crop the bounding box of pixels above HEAT_PERCENTILE of the heatmap."""
    threshold = np.percentile(grayscale_cam, HEAT_PERCENTILE)
    mask = grayscale_cam >= threshold
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return display_img.crop((c0, r0, c1 + 1, r1 + 1))


# ── Stage 1 & 2: GradCAM + embedding + patch extraction ───────────────────────
def run_pipeline(model: InceptionResnetV1) -> list[dict]:
    hook    = _EmbeddingHook(model)
    cam_gen = GradCAM(model=model, target_layers=[model.block8])
    dataset = FlatImageDataset([TEST_DIR], transform=None)
    records = []

    for path, label in tqdm(dataset.samples, desc="GradCAM + embed", unit="img"):
        pil_img    = Image.open(path).convert("RGB")
        img_np     = _pil_to_display_np(pil_img)           # float32 [0,1] H×W×3
        display    = Image.fromarray((img_np * 255).astype(np.uint8))
        inp        = _to_tensor(pil_img).unsqueeze(0).to(DEVICE)

        # Predict class (also primes the embedding hook)
        with torch.no_grad():
            pred = int(model(inp).argmax(1).item())

        # GradCAM for the predicted class (hook fires again → final embedding)
        grayscale_cam = cam_gen(
            input_tensor=inp,
            targets=[ClassifierOutputTarget(pred)],
        )[0]                                                # H×W float32 in [0,1]

        embedding = hook.value[0].numpy().copy()            # 512-d
        overlay   = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
        patch     = _extract_patch(grayscale_cam, display)

        records.append({
            "path"     : path,
            "label"    : label,
            "pred"     : pred,
            "heatmap"  : grayscale_cam,
            "overlay"  : overlay,           # uint8 H×W×3
            "patch"    : patch,             # PIL Image
            "embedding": embedding,
        })

    return records


# ── Save per-image overlays and patches ───────────────────────────────────────
def save_overlays_and_patches(records: list[dict]) -> None:
    for rec in tqdm(records, desc="Saving overlays & patches", unit="img"):
        stem = rec["path"].stem
        Image.fromarray(rec["overlay"]).save(OUT_DIR / "overlays" / f"{stem}_cam.jpg")
        rec["patch"].save(OUT_DIR / "patches" / f"{stem}_patch.jpg")


# ── Stage 3a: average heatmap per class ───────────────────────────────────────
def save_average_heatmaps(records: list[dict]) -> None:
    splits = {
        ("Autistic",     "All")    : [r for r in records if r["label"] == 0],
        ("Non_Autistic", "All")    : [r for r in records if r["label"] == 1],
        ("Autistic",     "Correct"): [r for r in records if r["label"] == 0 and r["pred"] == 0],
        ("Non_Autistic", "Correct"): [r for r in records if r["label"] == 1 and r["pred"] == 1],
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, ((cls, split), recs) in zip(axes.flat, splits.items()):
        if not recs:
            ax.axis("off")
            continue
        avg = np.mean([r["heatmap"] for r in recs], axis=0)
        im  = ax.imshow(avg, cmap="hot", vmin=0, vmax=1)
        ax.set_title(f"{cls}  [{split}]  n={len(recs)}", fontsize=10)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Average GradCAM Heatmap by Class\n(block8 target — 3×3 upsampled to 160×160)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = OUT_DIR / "avg_heatmaps_by_class.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Average heatmaps (class) → {out.name}")


# ── Stage 3b: UMAP + K-Means ──────────────────────────────────────────────────
def cluster_and_umap(records: list[dict]) -> None:
    embeddings  = np.stack([r["embedding"] for r in records])
    labels      = np.array([r["label"]     for r in records])

    scaler     = StandardScaler()
    emb_scaled = scaler.fit_transform(embeddings)

    reducer    = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    coords     = reducer.fit_transform(emb_scaled)

    km          = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20)
    cluster_ids = km.fit_predict(emb_scaled)

    for rec, cid in zip(records, cluster_ids):
        rec["cluster"] = int(cid)
        rec["umap"]    = coords[records.index(rec)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    class_colors = ["#e15759", "#4e79a7"]
    for idx, cls in enumerate(CLASSES):
        mask = labels == idx
        axes[0].scatter(coords[mask, 0], coords[mask, 1],
                        c=class_colors[idx], label=cls, alpha=0.65, s=18, linewidths=0)
    axes[0].set_title("UMAP — true class", fontsize=11)
    axes[0].legend(fontsize=9)
    axes[0].set_xlabel("UMAP-1"); axes[0].set_ylabel("UMAP-2")

    sc = axes[1].scatter(coords[:, 0], coords[:, 1],
                         c=cluster_ids, cmap="tab10", vmin=0, vmax=N_CLUSTERS - 1,
                         alpha=0.75, s=18, linewidths=0)
    plt.colorbar(sc, ax=axes[1], ticks=range(N_CLUSTERS), label="Cluster")
    axes[1].set_title(f"UMAP — K-Means (k={N_CLUSTERS})", fontsize=11)
    axes[1].set_xlabel("UMAP-1"); axes[1].set_ylabel("UMAP-2")

    plt.suptitle("512-d Penultimate Embedding Space (last_bn)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = OUT_DIR / "umap_clusters.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  UMAP + clusters          → {out.name}")


# ── Stage 3c: per-cluster GradCAM mosaic ──────────────────────────────────────
def save_cluster_mosaics(records: list[dict], max_shown: int = 8) -> None:
    for cid in range(N_CLUSTERS):
        recs   = [r for r in records if r["cluster"] == cid]
        sample = recs[:max_shown]
        n      = len(sample)
        if n == 0:
            continue

        ncols = min(n, 4)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.8, nrows * 2.8))
        axes = np.array(axes).reshape(-1) if n > 1 else np.array([axes])

        for ax, rec in zip(axes, sample):
            ax.imshow(rec["overlay"])
            t = CLASSES[rec["label"]][:3]
            p = CLASSES[rec["pred"]][:3]
            color = "limegreen" if rec["label"] == rec["pred"] else "tomato"
            ax.set_title(f"T:{t}  P:{p}", fontsize=7, color=color, pad=2)
            ax.axis("off")
        for ax in axes[n:]:
            ax.axis("off")

        aut_frac = sum(1 for r in recs if r["label"] == 0) / len(recs)
        acc      = sum(1 for r in recs if r["label"] == r["pred"]) / len(recs)
        plt.suptitle(
            f"Cluster {cid}  (n={len(recs)},  Aut={aut_frac:.0%},  acc={acc:.0%})",
            fontsize=10, fontweight="bold")
        plt.tight_layout()
        out = OUT_DIR / f"cluster_{cid}_mosaic.png"
        plt.savefig(out, dpi=120)
        plt.close()
        print(f"  Cluster {cid} mosaic          → {out.name}")


# ── Stage 3d: per-cluster average heatmap ─────────────────────────────────────
def save_cluster_avg_heatmaps(records: list[dict]) -> None:
    fig, axes = plt.subplots(1, N_CLUSTERS, figsize=(N_CLUSTERS * 2.8, 3.2))
    for cid, ax in enumerate(axes):
        recs = [r for r in records if r["cluster"] == cid]
        if not recs:
            ax.axis("off")
            continue
        avg      = np.mean([r["heatmap"] for r in recs], axis=0)
        aut_frac = sum(1 for r in recs if r["label"] == 0) / len(recs)
        ax.imshow(avg, cmap="hot", vmin=0, vmax=1)
        ax.set_title(f"C{cid}\nn={len(recs)}\nAut={aut_frac:.0%}", fontsize=8)
        ax.axis("off")

    plt.suptitle("Average GradCAM Heatmap per Cluster",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = OUT_DIR / "cluster_avg_heatmaps.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Cluster avg heatmaps     → {out.name}")


# ── Cluster composition report ─────────────────────────────────────────────────
def print_cluster_report(records: list[dict]) -> None:
    print("\n" + "═" * 62)
    print("  Cluster Composition Report")
    print("═" * 62)
    print(f"  {'C':>2}  {'N':>5}  {'Autistic':>8}  {'Non_Aut':>8}  {'Aut%':>5}  {'Acc':>6}")
    print("─" * 62)
    for cid in range(N_CLUSTERS):
        recs = [r for r in records if r["cluster"] == cid]
        n    = len(recs)
        aut  = sum(1 for r in recs if r["label"] == 0)
        non  = n - aut
        acc  = sum(1 for r in recs if r["label"] == r["pred"]) / n if n else 0
        print(f"  {cid:>2}  {n:>5}  {aut:>8}  {non:>8}  {aut/n:>4.0%}   {acc:>5.0%}")
    print("═" * 62)

    # Overall
    total = len(records)
    overall_acc = sum(1 for r in records if r["label"] == r["pred"]) / total
    print(f"\n  Total test images : {total}")
    print(f"  Overall accuracy  : {overall_acc:.2%}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    print("\n── Loading fine-tuned VGGFace2 checkpoint ──")
    model = load_model()

    print("── Stage 1 & 2: GradCAM + embedding + patch extraction ──")
    records = run_pipeline(model)

    print("── Saving overlays and patches ──")
    save_overlays_and_patches(records)

    print("── Stage 3a: Average heatmaps by class ──")
    save_average_heatmaps(records)

    print("── Stage 3b: UMAP + K-Means ──")
    cluster_and_umap(records)

    print("── Stage 3c: Cluster GradCAM mosaics ──")
    save_cluster_mosaics(records)

    print("── Stage 3d: Cluster average heatmaps ──")
    save_cluster_avg_heatmaps(records)

    print_cluster_report(records)

    print(f"\n  All outputs → {OUT_DIR}/")


if __name__ == "__main__":
    main()
