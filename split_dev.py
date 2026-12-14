"""
Carve a dev split from data/train/ into data/dev/.
Moves 10% of each class (Autistic, Non_Autistic) from train → dev.
Safe to inspect before running: set DRY_RUN = True.
"""

import os
import shutil
import random

SEED = 42
DEV_RATIO = 0.1
DRY_RUN = False

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
DEV_DIR = os.path.join(DATA_DIR, "dev")

CLASSES = ["Autistic", "Non_Autistic"]


def files_for_class(directory: str, cls: str) -> list[str]:
    return sorted(f for f in os.listdir(directory) if f.startswith(cls + "."))


def main() -> None:
    if os.path.exists(DEV_DIR) and os.listdir(DEV_DIR):
        print(f"dev/ already exists and is non-empty — aborting to avoid double-splitting.")
        return

    os.makedirs(DEV_DIR, exist_ok=True)

    random.seed(SEED)
    for cls in CLASSES:
        all_files = files_for_class(TRAIN_DIR, cls)
        n_dev = max(1, round(len(all_files) * DEV_RATIO))
        dev_files = random.sample(all_files, n_dev)

        for fname in dev_files:
            src = os.path.join(TRAIN_DIR, fname)
            dst = os.path.join(DEV_DIR, fname)
            if DRY_RUN:
                print(f"[dry-run] {src} → {dst}")
            else:
                shutil.move(src, dst)

        remaining = len(all_files) - n_dev
        print(f"{cls}: {len(all_files)} train → moved {n_dev} to dev, {remaining} remain in train")

    if not DRY_RUN:
        for split, d in [("train", TRAIN_DIR), ("dev", DEV_DIR)]:
            for cls in CLASSES:
                n = len(files_for_class(d, cls))
                print(f"  {split}/{cls}: {n}")


if __name__ == "__main__":
    main()
