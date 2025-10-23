import os
import tarfile
from tqdm import tqdm

# Update to your dataset base directory
base_dir = r"D:/hf_cache/hub/datasets--xingjunm--WildDeepfake/snapshots/f3835aaf281dd9f8d79b51c4e02f050d3f7af0b4/deepfake_in_the_wild"

def is_tar_file(filename):
    return filename.endswith(('.tar', '.tar.gz', '.tgz'))

def extract_tar_file(tar_path, extract_to):
    try:
        with tarfile.open(tar_path, 'r:*') as tar:
            tar.extractall(path=extract_to)
        print(f"✅ Extracted: {tar_path}")
        os.remove(tar_path)
        print(f"🗑️ Deleted: {tar_path}")
    except Exception as e:
        print(f"❌ Failed extracting {tar_path}: {e}")

# Recursively find all tar files
tar_files = []
for root, dirs, files in os.walk(base_dir):
    for file in files:
        if is_tar_file(file):
            tar_files.append(os.path.join(root, file))

print(f"\n🔍 Found {len(tar_files)} .tar/.tar.gz files to extract.\n")

# Extract each file
for tar_path in tqdm(tar_files, desc="Extracting tar files"):
    extract_to = os.path.dirname(tar_path)  # Extract in the same folder
    extract_tar_file(tar_path, extract_to)

print("\n✅ All tar files extracted and removed. Now run your flatten script.")
