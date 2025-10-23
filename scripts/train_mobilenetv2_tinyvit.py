import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.utils.class_weight import compute_class_weight
import math

# TinyViT Implementation
class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=96):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = [img_size // patch_size, img_size // patch_size]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]
        
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x

class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class TinyViTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, 
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop=attn_drop, proj_drop=drop)
        
        self.drop_path = nn.Identity() if drop_path <= 0. else nn.Dropout(drop_path)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class TinyViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=96, 
                 depth=6, num_heads=4, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1):
        super().__init__()
        
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, 
                                      in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # Stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TinyViTBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate, 
                         attn_drop=attn_drop_rate, drop_path=dpr[i])
            for i in range(depth)])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        # Initialize weights
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        for blk in self.blocks:
            x = blk(x)
            
        x = self.norm(x)
        x = self.avgpool(x.transpose(1, 2))
        x = torch.flatten(x, 1)
        return x

class HybridDeepfakeDetector(nn.Module):
    def __init__(self, num_classes=1, mobilenet_freeze_layers=5):
        super().__init__()
        
        # MobileNetV2 for feature extraction (shallow/mid-level features)
        self.mobilenet = models.mobilenet_v2(weights="IMAGENET1K_V1")
        
        # Remove the classifier
        self.mobilenet.classifier = nn.Identity()
        
        # Freeze early layers for stability
        for i, param in enumerate(self.mobilenet.features.parameters()):
            if i < mobilenet_freeze_layers:
                param.requires_grad = False
        
        # Feature dimension adapters
        self.feature_adapter = nn.Sequential(
            nn.Conv2d(1280, 384, kernel_size=1, bias=False),  # MobileNetV2 outputs 1280 channels
            nn.BatchNorm2d(384),
            nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d((28, 28))  # Larger spatial dimensions for patching
        )
        
        # TinyViT for attention and long-range dependencies
        self.tinyvit = TinyViT(
            img_size=28,  # Match the adapted feature size
            patch_size=4,  # Smaller patch size for 28x28 input
            in_chans=384,  # Input from MobileNetV2
            embed_dim=192,
            depth=6,
            num_heads=6,
            mlp_ratio=4.0,
            drop_rate=0.1,
            attn_drop_rate=0.1,
            drop_path_rate=0.1
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(1280 + 192, 512),  # MobileNetV2 + TinyViT features
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        # Spatial attention for feature enhancement
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(1280, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # MobileNetV2 feature extraction
        mobile_features = self.mobilenet.features(x)
        
        # Apply spatial attention
        attention_weights = self.spatial_attention(mobile_features)
        mobile_features_attended = mobile_features * attention_weights
        
        # Global average pooling for MobileNetV2 features
        mobile_global = F.adaptive_avg_pool2d(mobile_features_attended, (1, 1))
        mobile_global = mobile_global.view(mobile_global.size(0), -1)
        
        # Adapt features for TinyViT
        adapted_features = self.feature_adapter(mobile_features_attended)
        
        # TinyViT processing
        tinyvit_features = self.tinyvit(adapted_features)
        
        # Fusion
        combined_features = torch.cat([mobile_global, tinyvit_features], dim=1)
        output = self.fusion(combined_features)
        
        return output

# Enhanced training function with mixed precision and advanced optimizations
def train_model(model, train_loader, val_loader, device, epochs=30):
    # Advanced optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    
    # Cosine annealing with warm restarts
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    # Mixed precision training
    scaler = torch.amp.GradScaler('cuda')
    
    # Compute class weights
    classes = [s[1] for s in train_loader.dataset.samples]
    class_weights = compute_class_weight(
        class_weight='balanced', 
        classes=np.array([0, 1]), 
        y=classes
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    
    # Enhanced loss function
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights_tensor[1])
    
    # Training tracking
    best_val_acc = 0.0
    patience = 15
    epochs_no_improve = 0
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.float().unsqueeze(1).to(device)
            
            optimizer.zero_grad()
            
            # Mixed precision forward pass
            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            
            # Mixed precision backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            # Predictions
            with torch.no_grad():
                preds = (torch.sigmoid(outputs) > 0.5).float()
                train_loss += loss.item() * inputs.size(0)
                train_correct += (preds == targets).sum().item()
                train_total += targets.size(0)
            
            pbar.set_postfix({
                "Loss": f"{train_loss/train_total:.4f}",
                "Acc": f"{train_correct/train_total:.4f}",
                "LR": f"{optimizer.param_groups[0]['lr']:.2e}"
            })
        
        # Validation phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                inputs, targets = inputs.to(device), targets.float().unsqueeze(1).to(device)
                
                with torch.amp.autocast('cuda'):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                
                preds = (torch.sigmoid(outputs) > 0.5).float()
                val_loss += loss.item() * inputs.size(0)
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)
        
        val_acc = val_correct / val_total
        train_acc = train_correct / train_total
        
        scheduler.step()
        
        print(f"✅ Epoch {epoch+1}/{epochs}:")
        print(f"   Train Loss: {train_loss/train_total:.4f}, Train Acc: {train_acc:.4f}")
        print(f"   Val Loss: {val_loss/val_total:.4f}, Val Acc: {val_acc:.4f}")
        print(f"   LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
            }, "hybrid_deepfake_best.pth")
            print("✅ Best model saved!")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"⛔ Early stopping at epoch {epoch+1}")
                break
    
    return best_val_acc

def main():
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")
    
    # Paths
    data_dir = "D:/deepfake-detection-project/deepfake-detection-project/data/preprocessed"
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    
    # Enhanced data transforms
    img_size = 224
    batch_size = 24  # Reduced for hybrid model
    epochs = 15
    
    # Advanced augmentation
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2))
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Datasets
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    
    print(f"✅ Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Initialize hybrid model
    model = HybridDeepfakeDetector(num_classes=1)
    model = model.to(device)
    
    # Model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Total parameters: {total_params:,}")
    print(f"✅ Trainable parameters: {trainable_params:,}")
    
    # Train model
    best_acc = train_model(model, train_loader, val_loader, device, epochs)
    
    print(f"🎯 Training complete! Best validation accuracy: {best_acc:.4f}")
    print("✅ Hybrid model ready for deployment!")

if __name__ == "__main__":
    main()