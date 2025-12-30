import os, cv2, torch, numpy as np
from PIL import Image
import torchvision.transforms as T
import torchvision.models.video as video_models
import torch.nn as nn
from torch.cuda.amp import autocast
from tqdm import tqdm
from collections import deque
from torchvision.models.video import R3D_18_Weights

# ======================================================
# Model Definition (same as training)
# ======================================================
class Deepfake3DModel(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = video_models.r3d_18(weights=R3D_18_Weights.DEFAULT if pretrained else None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, x):
        return self.backbone(x).squeeze(1)

# ======================================================
# Video Prediction + Output Writing
# ======================================================
def predict_video_file(model_path, input_video, output_video="output_result.mp4", clip_len=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Using device: {device}\n")

    # Load model
    model = Deepfake3DModel(pretrained=False).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Transform setup
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225])
    ])

    # Video setup
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        print("❌ Could not open video file.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    print(f"🎞 Processing video: {input_video}")
    print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}\n")

    frame_buffer = deque(maxlen=clip_len)
    preds_buffer = deque(maxlen=10)
    font = cv2.FONT_HERSHEY_SIMPLEX

    frame_idx = 0
    with torch.no_grad():
        with autocast():
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(rgb_frame)
                tensor_frame = transform(pil_frame)
                frame_buffer.append(tensor_frame)

                # Once clip is ready
                if len(frame_buffer) == clip_len:
                    clip_tensor = torch.stack(list(frame_buffer), dim=1).unsqueeze(0).to(device)
                    logits = model(clip_tensor)
                    prob_fake = torch.sigmoid(logits).cpu().item()
                    preds_buffer.append(prob_fake)

                    avg_fake = np.mean(preds_buffer)
                    avg_real = 1 - avg_fake
                    label = "FAKE" if avg_fake > 0.5 else "REAL"

                    color = (0, 0, 255) if label == "FAKE" else (0, 255, 0)
                    text = f"{label} | Fake: {avg_fake*100:.2f}% | Real: {avg_real*100:.2f}%"
                    cv2.putText(frame, text, (20, 50), font, 0.8, color, 2, cv2.LINE_AA)

                out.write(frame)

                # Optional: progress bar in terminal
                if frame_idx % 50 == 0:
                    print(f"Processed {frame_idx}/{total_frames} frames...")

    cap.release()
    out.release()
    print("\n✅ Prediction completed!")
    print(f"Output saved to: {os.path.abspath(output_video)}")

# ======================================================
# Run Prediction
# ======================================================
if __name__ == "__main__":
    predict_video_file(
        model_path="best_model_1.pth",  # path to trained model
        input_video=r"C:\Users\Jeeva\Downloads\download (2).mp4",  # input test video
        output_video="predicted_output4.mp4",  # output video file
        clip_len=16
    )
