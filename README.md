# DeepFake Detection with MobileNetV2 + PyTorch

A GPU-efficient pipeline for **real-time deepfake detection** on the **WildDeepFake dataset** with >90% accuracy.

---

## 📂 Folder Structure

- `data/preprocessed/train`, `val`, `test`
- `scripts/train_mobilenetv2_qat.py` - Training pipeline
- `scripts/evaluate_model.py` - Evaluates accuracy, F1, ROC-AUC
- `scripts/export_torchscript.py` - Exports TorchScript for fast inference
- `scripts/realtime_inference.py` - Real-time webcam/video detection

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
