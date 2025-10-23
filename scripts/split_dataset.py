import os
import random
import shutil
from pathlib import Path

# === CONFIG ===
RANDOM_SEED = 42  # for reproducibility
SRC_DIR = Path("data/raw")
DST_DIR = Path("data/preprocessed")

CLASSES = ["real", "fake"]
SPLITS = {"train": 0.7, "val": 0.15, "test": 0.15}
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

random.seed(RANDOM_SEED)

# === UTILS ===
def get_all_images(folder):
    return [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()]

def make_dir(path):
    path.mkdir(parents=True, exist_ok=True)

# === MAIN SPLIT ===
for cls in CLASSES:
    src_cls_dir = SRC_DIR / cls
    images = get_all_images(src_cls_dir)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])
    n_test = n - n_train - n_val

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }

    for split_name, split_images in splits.items():
        dst_split_dir = DST_DIR / split_name / cls
        make_dir(dst_split_dir)

        for img in split_images:
            shutil.copy2(img, dst_split_dir / img.name)

        print(f"✅ {cls.capitalize()} {split_name}: {len(split_images):,} images")

print("✅ Dataset split complete! New structure:")
print(f"   {DST_DIR}/train/[real|fake] (~70%)")
print(f"   {DST_DIR}/val/[real|fake]   (~15%)")
print(f"   {DST_DIR}/test/[real|fake]  (~15%)")
