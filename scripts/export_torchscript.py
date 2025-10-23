import torch
from torchvision import models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")

model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = torch.nn.Linear(model.last_channel, 1)
model.load_state_dict(torch.load("best_mobilenetv2_qat.pth", map_location=device))
model = model.to(device)
model.eval()

# Dummy input
dummy_input = torch.randn(1, 3, 224, 224).to(device)

# Export
traced_script_module = torch.jit.trace(model, dummy_input)
traced_script_module.save("mobilenetv2_qat_scripted.pt")
print("✅ TorchScript model exported: mobilenetv2_qat_scripted.pt")
