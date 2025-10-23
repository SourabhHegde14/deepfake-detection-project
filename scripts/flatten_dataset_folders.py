import os
import shutil
from tqdm import tqdm

# ⚡ CONFIG
base_dir = r"D:/hf_cache/hub/datasets--xingjunm--WildDeepfake/snapshots/f3835aaf281dd9f8d79b51c4e02f050d3f7af0b4/deepfake_in_the_wild"
folders = ['fake_train', 'fake_test', 'real_train', 'real_test']

# Valid image extensions
valid_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

def flatten_folder(target_folder):
    print(f"\nFlattening: {target_folder}")
    image_paths = []
    
    for root, dirs, files in os.walk(target_folder):
        for file in files:
            if os.path.splitext(file)[1].lower() in valid_exts:
                image_paths.append(os.path.join(root, file))

    print(f"Found {len(image_paths)} images to move in {os.path.basename(target_folder)}.")
    
    for img_path in tqdm(image_paths, desc=f"Moving into {os.path.basename(target_folder)}"):
        try:
            new_name = os.path.basename(img_path)
            dst_path = os.path.join(target_folder, new_name)
            count = 1
            while os.path.exists(dst_path):
                name, ext = os.path.splitext(new_name)
                dst_path = os.path.join(target_folder, f"{name}_{count}{ext}")
                count += 1
            shutil.move(img_path, dst_path)
        except Exception as e:
            print(f"❌ Failed moving {img_path}: {e}")

    # Remove empty folders
    for root, dirs, _ in os.walk(target_folder, topdown=False):
        for d in dirs:
            dir_path = os.path.join(root, d)
            if not os.listdir(dir_path):
                os.rmdir(dir_path)

    print(f"✅ {os.path.basename(target_folder)} flattened and cleaned.")

if __name__ == "__main__":
    for folder in folders:
        folder_path = os.path.join(base_dir, folder)
        flatten_folder(folder_path)
    print("\n✅ All folders flattened and cleaned.")