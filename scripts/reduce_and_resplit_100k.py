import os
import random
import shutil
from tqdm import tqdm

random.seed(42)

# Set your base paths
base_dir = r"D:/hf_cache/hub/datasets--xingjunm--WildDeepfake/snapshots/f3835aaf281dd9f8d79b51c4e02f050d3f7af0b4/deepfake_in_the_wild"
output_base = r"D:/deepfake-detection-project/deepfake-detection-project/data_100k"

splits = {
    "train": 35000,
    "val": 7500,
    "test": 7500
}

# Recursively collect images
def collect_images(root_dir):
    image_paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(dirpath, f))
    return image_paths

real_images = collect_images(os.path.join(base_dir, "real_train")) + collect_images(os.path.join(base_dir, "real_test"))
fake_images = collect_images(os.path.join(base_dir, "fake_train")) + collect_images(os.path.join(base_dir, "fake_test"))

print(f"Found {len(real_images)} real images, {len(fake_images)} fake images.")

# Shuffle
random.shuffle(real_images)
random.shuffle(fake_images)

# Determine counts
total_per_class = sum(splits.values())  # 50000 per class
real_images = real_images[:total_per_class]
fake_images = fake_images[:total_per_class]

# Create output directories
for split in splits.keys():
    for cls in ["real", "fake"]:
        os.makedirs(os.path.join(output_base, split, cls), exist_ok=True)

# Copy images
def copy_split(images, cls):
    idx = 0
    for split, count in splits.items():
        out_dir = os.path.join(output_base, split, cls)
        for _ in tqdm(range(count), desc=f"Copying {split}/{cls}"):
            if idx >= len(images):
                print(f"⚠️ Not enough images in {cls}, copied {idx} images.")
                return
            src = images[idx]
            dst = os.path.join(out_dir, os.path.basename(src))
            shutil.copy2(src, dst)
            idx += 1

copy_split(real_images, "real")
copy_split(fake_images, "fake")

print("✅ Reduced dataset with 100,000 images created and split cleanly.")
