import os
import cv2
from tqdm import tqdm
from datasets import load_dataset

# ⚡ Force Hugging Face cache to D:/hf_cache
os.environ["HF_DATASETS_CACHE"] = "D:/hf_cache"
os.environ["HF_HOME"] = "D:/hf_cache"

# ⚡ CONFIG
output_base = "D:/deepfake-detection-project/deepfake-detection-project/data/extracted_frames"
splits = ['train', 'validation', 'test']
classes = ['real', 'fake']

# Ensure output directories
for split in splits:
    for cls in classes:
        os.makedirs(os.path.join(output_base, split, cls), exist_ok=True)

# Frame extraction function
def extract_frames_from_array(video_array, output_dir, file_prefix, frame_skip=10):
    temp_video_path = "D:/deepfake-detection-project/deepfake-detection-project/temp_video.mp4"
    with open(temp_video_path, "wb") as f:
        f.write(video_array)

    cap = cv2.VideoCapture(temp_video_path)
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_skip == 0:
            frame_name = f"{file_prefix}_{saved_count}.jpg"
            frame_path = os.path.join(output_dir, frame_name)
            cv2.imwrite(frame_path, frame)
            saved_count += 1
        frame_count += 1

    cap.release()
    os.remove(temp_video_path)

# Load dataset
ds = load_dataset("xingjunm/WildDeepfake")

for split in splits:
    print(f"\n🚀 Processing split: {split}")
    for idx, sample in tqdm(enumerate(ds[split]), total=len(ds[split]), desc=f"Extracting frames for {split}"):
        label = 'real' if sample['label'] == 0 else 'fake'
        video_array = sample['video']['bytes']
        file_prefix = f"{split}_{label}_{idx}"
        output_dir = os.path.join(output_base, split, label)
        extract_frames_from_array(video_array, output_dir, file_prefix, frame_skip=10)

print("\n✅ WildDeepfake dataset downloaded, extracted, and structured successfully on your D: drive!")
