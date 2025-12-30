"""
Final Testing Script: Spatio-Temporal Deepfake Detection (3D CNN)
Dataset: Celeb-DF v1
Author: Jeeva + GPT-5
"""

import os, glob, cv2
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models.video as video_models
from tqdm import tqdm
from torch.cuda.amp import autocast

# ======================================================
# Model Definition (same as training)
# ======================================================
class Deepfake3DModel(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = video_models.r3d_18(pretrained=pretrained)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, x):
        return self.backbone(x).squeeze(1)

# ======================================================
# Frame Extraction
# ======================================================
def extract_frames(video_path, max_frames=None):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    return frames

# ======================================================
# Prediction Function
# ======================================================
def predict_video(model, video_path, clip_len=16, device='cuda'):
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225])
    ])

    frames = extract_frames(video_path)
    if len(frames) < clip_len:
        print(f"⚠️ Skipping {Path(video_path).name} (only {len(frames)} frames)")
        return None, None, None

    probs = []
    model.eval()
    with torch.no_grad():
        with autocast():
            for start in range(0, len(frames) - clip_len + 1, clip_len // 2):
                clip_frames = frames[start:start + clip_len]
                clip_tensors = [transform(Image.fromarray(f)) for f in clip_frames]
                clip_tensor = torch.stack(clip_tensors, dim=1).unsqueeze(0).to(device)
                logits = model(clip_tensor)
                prob_fake = torch.sigmoid(logits).cpu().item()
                probs.append(prob_fake)

    avg_fake_prob = np.mean(probs)
    avg_real_prob = 1 - avg_fake_prob
    label = "FAKE" if avg_fake_prob >= 0.5 else "REAL"

    print(f"\n🎬 {Path(video_path).name}")
    print(f"   ➤ Predicted: {label}")
    print(f"   ➤ Fake Probability: {avg_fake_prob * 100:.2f}%")
    print(f"   ➤ Real Probability: {avg_real_prob * 100:.2f}%")

    return avg_fake_prob, avg_real_prob, label

# ======================================================
# Batch Testing
# ======================================================
def test_folder(model_path, test_dir, clip_len=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Using device: {device}\n")

    # Load model
    model = Deepfake3DModel(pretrained=False).to(device)
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        model.load_state_dict(state["model_state"])
    else:
        model.load_state_dict(state)
    model.eval()

    # Collect test videos
    video_files = sorted(glob.glob(os.path.join(test_dir, "*.mp4")))
    if len(video_files) == 0:
        print(f"No .mp4 files found in {test_dir}")
        return

    print(f"Found {len(video_files)} videos for testing.\n")

    results = []
    for video_path in tqdm(video_files, desc="🔍 Analyzing Videos"):
        fake_prob, real_prob, label = predict_video(model, video_path, clip_len=clip_len, device=device)
        if fake_prob is not None:
            results.append((video_path, fake_prob, real_prob, label))

    print("\n================= ✅ FINAL RESULTS =================\n")
    for path, fake_prob, real_prob, label in results:
        print(f"{os.path.basename(path)} → {label} | Fake: {fake_prob*100:.2f}% | Real: {real_prob*100:.2f}%")

    return results

# ======================================================
# Run Example
# ======================================================
if __name__ == "__main__":
    test_folder(
        model_path="best_model_1.pth",  # from your training
        test_dir=r"D:\CV PROJECT DEEPFAKE\test_sample",  # test folder with .mp4 files
        clip_len=16
    )
