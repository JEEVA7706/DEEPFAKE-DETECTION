
import cv2, os
from pathlib import Path

# Input: original videos
INPUT_ROOT = r"D:\CV PROJECT DEEPFAKE\data_sam" 
# Output: extracted frames
OUTPUT_ROOT = r"D:\CV PROJECT DEEPFAKE\new_data"   
CATEGORIES = ["real", "fake"]

def extract_frames(video_path, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (224, 224))
        out_name = os.path.join(save_dir, f"frame_{frame_id:05d}.jpg")
        cv2.imwrite(out_name, frame)
        frame_id += 1
    cap.release()
    print(f"Extracted {frame_id} frames from {video_path.name}")

for cat in CATEGORIES:
    cat_path = Path(INPUT_ROOT)/cat
    out_cat = Path(OUTPUT_ROOT)/cat
    out_cat.mkdir(parents=True, exist_ok=True)
    for video in cat_path.glob("*.mp4"):
        vid_name = video.stem
        extract_frames(video, out_cat/vid_name)
