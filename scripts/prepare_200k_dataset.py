import os
import shutil
from pathlib import Path
import random
from tqdm import tqdm

# Source folders
base_path = Path(r"D:/hf_cache/hub/datasets--xingjunm--WildDeepfake/snapshots/f3835aaf281dd9f8d79b51c4e02f050d3f7af0b4/deepfake_in_the_wild")
real_folders = [base_path / "real_train", base_path / "real_test"]
fake_folders = [base_path / "fake_train", base_path / "fake_test"]

# Destination folders
target_real = Path("data/raw/real")
target_fake = Path("data/raw/fake")
target_real.mkdir(parents=True, exist_ok=True)
target_fake.mkdir(parents=True, exist_ok=True)

# Function to collect all images from folders
def gather_images(folders):
    image_paths = []
    for folder in folders:
        for ext in ('*.jpg', '*.jpeg', '*.png'):
            image_paths.extend(folder.rglob(ext))
    return image_paths

# Gather and sample
real_images = gather_images(real_folders)
fake_images = gather_images(fake_folders)
print(f"Found {len(real_images)} real images, {len(fake_images)} fake images.")

# Ensure enough images
if len(real_images) < 100000 or len(fake_images) < 100000:
    print("❌ Not enough images in source folders. Aborting.")
    exit()

selected_real = random.sample(real_images, 100000)
selected_fake = random.sample(fake_images, 100000)

# Copy with progress
def copy_images(selected_list, target_folder, label):
    for src_path in tqdm(selected_list, desc=f"Copying {label}", unit="image"):
        dst_path = target_folder / src_path.name
        shutil.copy2(src_path, dst_path)

copy_images(selected_real, target_real, "real")
copy_images(selected_fake, target_fake, "fake")

print("✅ Dataset prepared in 'data/raw' with 100,000 real and 100,000 fake images.")
