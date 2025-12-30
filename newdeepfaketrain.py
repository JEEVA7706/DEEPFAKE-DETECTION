"""
Optimized Training Script: Deepfake Detection with 3D CNN (R3D-18)
Dataset: Celeb-DF v1
Optimized for GPU and Mixed Precision Training
"""

import os, glob
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
import torchvision.models.video as video_models
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.cuda.amp import autocast, GradScaler

# ===============================
# Dataset Class
# ===============================
class VideoClipDataset(Dataset):
    def __init__(self, root_dir, clip_len=16, transform=None):
        self.root_dir = Path(root_dir)
        self.clip_len = clip_len
        self.transform = transform
        self.samples = []

        if not self.root_dir.exists():
            raise ValueError(f"Dataset folder not found: {self.root_dir}")

        for label_name, label in [('real', 0), ('fake', 1)]:
            folder = self.root_dir / label_name
            if not folder.exists():
                print(f"⚠️ Warning: Folder missing: {folder}")
                continue
            video_folders = list(folder.iterdir())
            if len(video_folders) == 0:
                print(f"⚠️ Warning: No videos found in {folder}")
            for video_folder in video_folders:
                frames = sorted(glob.glob(str(video_folder / "frame_*.jpg")))
                if len(frames) < clip_len:
                    continue
                stride = max(1, clip_len // 2)
                for start in range(0, len(frames) - clip_len + 1, stride):
                    self.samples.append((video_folder, start, label))

        print(f"✅ Total samples collected: {len(self.samples)}")
        if len(self.samples) == 0:
            raise ValueError("No valid samples found. Check dataset structure and frame naming.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        folder, start, label = self.samples[idx]
        frames = []
        for i in range(start, start + self.clip_len):
            img_path = folder / f"frame_{i:05d}.jpg"
            img = Image.open(img_path).convert("RGB")
            if self.transform:
                img = self.transform(img)
            else:
                img = T.ToTensor()(img)
            frames.append(img)
        clip = torch.stack(frames, dim=1)  # C x T x H x W
        return clip, torch.tensor(label, dtype=torch.float32)

# ===============================
# Model
# ===============================
class Deepfake3DModel(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = video_models.r3d_18(pretrained=pretrained)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, x):
        return self.backbone(x).squeeze(1)

# ===============================
# Metrics
# ===============================
def compute_metrics(y_true, y_probs, threshold=0.5):
    y_pred = (np.array(y_probs) >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return acc, prec, rec, f1

# ===============================
# Training Function
# ===============================
def train_model(data_dir, epochs=5, batch_size=4, clip_len=16, lr=1e-4):
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Using device: {device}")

    # Data transforms
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset loading
    dataset = VideoClipDataset(data_dir, clip_len=clip_len, transform=transform)
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    print(f"📊 Training samples: {len(train_ds)}, Validation samples: {len(val_ds)}")

    # Dataloaders (optimized)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Model setup
    model = Deepfake3DModel(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scaler = GradScaler()

    best_val_f1 = -1
    for epoch in range(epochs):
        # ===== Training =====
        model.train()
        train_losses, y_true, y_pred_probs = [], [], []

        for clips, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1} [Training]", ncols=100):
            clips, labels = clips.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()

            with autocast():
                logits = model(clips)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(loss.item())
            y_true.extend(labels.cpu().numpy())
            y_pred_probs.extend(torch.sigmoid(logits).detach().cpu().numpy())

        acc, prec, rec, f1 = compute_metrics(y_true, y_pred_probs)
        print(f"🧠 Train | Loss: {np.mean(train_losses):.4f} | Acc: {acc:.3f} | F1: {f1:.3f}")

        # ===== Validation =====
        model.eval()
        val_losses, y_true, y_pred_probs = [], [], []
        with torch.no_grad(), autocast():
            for clips, labels in tqdm(val_loader, desc=f"Epoch {epoch + 1} [Validation]", ncols=100):
                clips, labels = clips.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                logits = model(clips)
                loss = criterion(logits, labels)
                val_losses.append(loss.item())
                y_true.extend(labels.cpu().numpy())
                y_pred_probs.extend(torch.sigmoid(logits).cpu().numpy())

        acc, prec, rec, f1 = compute_metrics(y_true, y_pred_probs)
        print(f"📈 Val | Loss: {np.mean(val_losses):.4f} | Acc: {acc:.3f} | F1: {f1:.3f}")

        # Save best model
        if f1 > best_val_f1:
            best_val_f1 = f1
            torch.save(model.state_dict(), "best_model_1.pth")
            print("💾 Saved best model.")

    print("✅ Training completed successfully!")

 # Run Training
# ===============================
if __name__ == "__main__":
    train_model(
        data_dir=r"D:\CV PROJECT DEEPFAKE\new_data",
        epochs=3,
        batch_size=4,
        clip_len=16,
        lr=1e-4
    )
