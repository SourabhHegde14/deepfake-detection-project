import torch
import pprint

def inspect_checkpoint(filepath):
    print(f"🔍 Loading checkpoint from: {filepath}")
    checkpoint = torch.load(filepath, map_location='cpu')

    print("\n📂 Checkpoint Keys:")
    for key in checkpoint.keys():
        print(f"  └── {key}")

    # ---------------------------
    # Meta Info: Epochs & Metrics
    # ---------------------------
    print("\n📈 Training Metadata:")
    meta_keys = ['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc', 'learning_rate', 'timestamp', 'notes']
    for key in meta_keys:
        if key in checkpoint:
            print(f"  └── {key}: {checkpoint[key]}")
    
    # ---------------------------
    # Model Details
    # ---------------------------
    if 'model_state_dict' in checkpoint:
        model_state = checkpoint['model_state_dict']
        print(f"\n🧠 Model State Dict: {len(model_state)} layers")
        first_layers = list(model_state.items())[:5]
        print("  📌 First 5 Layers:")
        for name, tensor in first_layers:
            print(f"    - {name}: {tuple(tensor.shape)}")
    else:
        print("\n⚠️ No model_state_dict found.")

    # ---------------------------
    # Optimizer Details
    # ---------------------------
    if 'optimizer_state_dict' in checkpoint:
        print("\n🛠 Optimizer State: Present")
        opt_state = checkpoint['optimizer_state_dict']
        if isinstance(opt_state, dict) and 'state' in opt_state:
            param_groups = opt_state.get('param_groups', [])
            print(f"  └── Param Groups: {len(param_groups)}")
            for i, group in enumerate(param_groups):
                print(f"     Group {i+1}:")
                for k, v in group.items():
                    if isinstance(v, float):
                        print(f"       {k}: {v}")
        else:
            print("  └── Optimizer state dict structure unknown.")
    else:
        print("\n⚠️ No optimizer_state_dict found.")

    # ---------------------------
    # Scheduler Details (if any)
    # ---------------------------
    if 'scheduler_state_dict' in checkpoint:
        print("\n📊 Scheduler State: Present")
        scheduler_state = checkpoint['scheduler_state_dict']
        pprint.pprint(scheduler_state)
    else:
        print("\nℹ️ No scheduler_state_dict found.")

    # ---------------------------
    # Custom Notes or Tags
    # ---------------------------
    custom_keys = [k for k in checkpoint.keys() if k not in (
        'epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc',
        'model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict'
    )]
    if custom_keys:
        print("\n📝 Other Custom Data:")
        for key in custom_keys:
            print(f"  └── {key}: {checkpoint[key]}")
    else:
        print("\n✅ No extra custom data found.")

# 🔧 Usage
if __name__ == '__main__':
    checkpoint_path = 'hybrid_deepfake_best.pth'  # Change if needed
    inspect_checkpoint(checkpoint_path)
