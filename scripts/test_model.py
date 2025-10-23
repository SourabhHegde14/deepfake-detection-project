import os
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import sys
sys.path.append("..")  # Add parent dir to sys.path

from train_mobilenetv2_tinyvit import HybridDeepfakeDetector


def test_model(model_path, test_dir, batch_size=24, img_size=224, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")
    
    # Transforms for test set
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load test data
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print(f"✅ Loaded {len(test_dataset)} test samples")
    
    # Load model
    model = HybridDeepfakeDetector(num_classes=1)
    model.load_state_dict(torch.load(model_path)["model_state_dict"])
    model.to(device)
    model.eval()
    
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device).float().unsqueeze(1)

            outputs = model(inputs)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    # Convert to binary
    all_preds = [int(p[0]) for p in all_preds]
    all_targets = [int(t[0]) for t in all_targets]
    
    # Metrics
    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    cm = confusion_matrix(all_targets, all_preds)

    print(f"\n📊 Test Performance on Unseen Data:")
    print(f"   Accuracy : {acc:.4f}")
    print(f"   Precision: {prec:.4f}")
    print(f"   Recall   : {rec:.4f}")
    print(f"   F1-Score : {f1:.4f}")
    print(f"\n🧾 Confusion Matrix:\n{cm}")
    print(f"\n📝 Classification Report:\n{classification_report(all_targets, all_preds, target_names=test_dataset.classes)}")

if __name__ == "__main__":
    # Update these paths
    MODEL_PATH = "hybrid_deepfake_best.pth"
    TEST_DIR = "D:/deepfake-detection-project/deepfake-detection-project/data/preprocessed/test"

    test_model(MODEL_PATH, TEST_DIR)
