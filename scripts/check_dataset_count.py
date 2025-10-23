import os
from pathlib import Path

def count_images(folder):
    exts = ['.jpg', '.jpeg', '.png']
    return sum(1 for file in folder.glob('*') if file.suffix.lower() in exts)

def print_count(label, count):
    print(f"✅ {label}: {count:,} images")

# === RAW DATA COUNTS ===
raw_real = Path("data/raw/real")
raw_fake = Path("data/raw/fake")

if not raw_real.exists() or not raw_fake.exists():
    print("❌ 'data/raw/real' or 'data/raw/fake' does not exist.")
else:
    raw_real_count = count_images(raw_real)
    raw_fake_count = count_images(raw_fake)
    print_count("Images in data/raw/real", raw_real_count)
    print_count("Images in data/raw/fake", raw_fake_count)
    print_count("Total images in raw dataset", raw_real_count + raw_fake_count)

print("\n=== Checking preprocessed dataset ===")

# === PREPROCESSED DATA COUNTS ===
preprocessed_root = Path("data/preprocessed")
splits = ["train", "val", "test"]
classes = ["real", "fake"]

total_preprocessed = 0

for split in splits:
    split_total = 0
    for cls in classes:
        folder = preprocessed_root / split / cls
        if folder.exists():
            count = count_images(folder)
            print_count(f"{split}/{cls}", count)
            split_total += count
        else:
            print(f"⚠️ {folder} does not exist.")
    print_count(f"Total in {split}", split_total)
    total_preprocessed += split_total

print("\n✅ Total images in preprocessed dataset:", f"{total_preprocessed:,}")
