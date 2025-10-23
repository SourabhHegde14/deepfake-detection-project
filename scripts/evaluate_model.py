import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from train_mobilenetv2_tinyvit import get_model  # Ensure this exists
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 🔧 SETTINGS
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "hybrid_deepfake_best.pth"
BATCH_SIZE = 32
NUM_CLASSES = 2

# 📦 Dataset & Transforms (adapt this to your dataset)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# 🧪 Validation or Test Dataset
test_dataset = datasets.ImageFolder(root="data/test", transform=transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 📥 Load Model
print("🔍 Loading model...")
model = get_model(num_classes=NUM_CLASSES)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(DEVICE)
model.eval()

# 🧠 Inference & Metrics
all_preds, all_labels = [], []

print("🔎 Evaluating...")
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        preds = torch.argmax(F.softmax(outputs, dim=1), dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# 📊 Compute Scores
print("\n📈 Classification Report:")
print(classification_report(all_labels, all_preds, target_names=["Real", "Fake"], digits=4))

print("📉 Confusion Matrix:")
cm = confusion_matrix(all_labels, all_preds)
print(cm)
