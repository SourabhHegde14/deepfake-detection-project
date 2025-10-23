import torch

# Replace with the actual path if it's not in current directory
checkpoint_path = "hybrid_deepfake_detector_best.pth"

checkpoint = torch.load(checkpoint_path, map_location='cpu')  # or 'cuda' if needed

# Print what's inside
print("🧾 Keys in checkpoint:", checkpoint.keys())
print("📊 Trained up to epoch:", checkpoint['epoch'])
print("🏆 Best validation accuracy:", checkpoint['best_val_acc'])
