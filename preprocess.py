"""
preprocess.py

Mirrors (horizontal flip) all images in data/train/ and data/dev/ in-place.
Creates a *_mirror.jpg copy next to each original. Safe to re-run — skips existing mirrors.
"""

from pathlib import Path
from PIL import Image

DATA_DIR  = Path(__file__).parent / "data"
TRAIN_DIR = DATA_DIR / "train"
DEV_DIR   = DATA_DIR / "dev"


def mirror_directory(directory: Path) -> None:
    originals = [
        f for f in sorted(directory.iterdir())
        if f.suffix.lower() in (".jpg", ".jpeg", ".png") and "_mirror" not in f.stem
    ]
    created = 0
    for img_path in originals:
        mirror_path = img_path.with_stem(img_path.stem + "_mirror")
        if mirror_path.exists():
            continue
        Image.open(img_path).convert("RGB").transpose(Image.FLIP_LEFT_RIGHT).save(mirror_path)
        created += 1
    skipped = len(originals) - created
    print(f"  {directory.name}/: {created} mirrors created, {skipped} already existed ({len(originals)} originals)")


def mirror_splits() -> None:
    print("── Mirroring train/ and dev/ ──")
    mirror_directory(TRAIN_DIR)
    mirror_directory(DEV_DIR)


if __name__ == "__main__":
    mirror_splits()
