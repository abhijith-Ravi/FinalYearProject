import os
import torch
import torch.nn as nn
import numpy as np
import cv2
import clip
import pandas as pd
from PIL import Image
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Starting local extraction on: {device}")

def sample_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"No frames in video: {video_path}")
    indices = np.linspace(0, total_frames - 1, num_frames).astype(int)
    frames = []
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        if frame_id in indices:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_id += 1
    cap.release()
    return frames

class CLIPImageEncoder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        self.model.eval()

    def encode(self, frames):
        images = [self.preprocess(Image.fromarray(f)) for f in frames]
        images = torch.stack(images).to(self.device)
        with torch.no_grad():
            embeddings = self.model.encode_image(images)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        return embeddings

class TemporalAttentionPooling(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.attn_fc = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dim // 4, 1)
        )

    def forward(self, x):  
        x = x.float()
        proj_x = self.proj(x)
        attn_logits = self.attn_fc(proj_x)
        weights = torch.softmax(attn_logits, dim=0).squeeze(-1)
        pooled = (weights.unsqueeze(-1) * x).sum(dim=0)
        return pooled, weights

class VideoEncoder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.frame_encoder = CLIPImageEncoder(self.device)
        self.pooling = TemporalAttentionPooling().to(self.device)

    def encode(self, video_path, num_frames=16):
        frames = sample_frames(video_path, num_frames)
        frame_embeddings = self.frame_encoder.encode(frames)
        video_embedding, weights = self.pooling(frame_embeddings)
        return video_embedding

def build_video_index(video_root):
    video_map = {}
    for folder in os.listdir(video_root):
        folder_path = os.path.join(video_root, folder)
        if not os.path.isdir(folder_path):
            continue
        for file in os.listdir(folder_path):
            if file.endswith((".mp4", ".avi", ".webm")):
                video_id = os.path.splitext(file)[0]
                video_map[video_id] = os.path.join(folder_path, file)
    return video_map

if __name__ == "__main__":
    print("-" * 50)
    print("VQA Feature Extractor (Local Machine)")
    print("-" * 50)

    # ==========================================
    # ⚠️ EDIT THESE TWO PATHS BEFORE RUNNING ⚠️
    # ==========================================
    VIDEO_ROOT = r"C:\path\to\your\22GB_Videos\Training"  # Your giant video folder
    CSV_PATH = r"C:\path\to\your\train.csv"               # The training CSV
    OUTPUT_FILE = "video_features.pt"                     # The 10 MB file to upload
    
    # 1. Build Index
    print(f"Building video index from {VIDEO_ROOT}...")
    video_map = build_video_index(VIDEO_ROOT)
    print(f"Found {len(video_map)} videos on disk.")
    if len(video_map) == 0:
        print("ERROR: No videos found. Did you set VIDEO_ROOT correctly?")
        exit()

    # 2. Get required IDs from CSV
    print(f"Reading CSV from {CSV_PATH}...")
    full_data = pd.read_csv(CSV_PATH)
    required_ids = full_data["video"].astype(int).astype(str).unique()
    print(f"CSV requires {len(required_ids)} unique videos.")

    # 3. Initialize Encoder
    video_encoder = VideoEncoder(device=device)
    
    # 4. Extract
    video_features = {}
    missing_vids = []

    for vid_id in tqdm(required_ids, desc="Extracting"):
        if vid_id in video_map:
            video_path = video_map[vid_id]
            try:
                # 💡 MAGIC HAPPENS HERE:
                # We save with the video ID as the key, NOT the path!
                # This makes it completely independent of your local PC paths vs Google Drive paths.
                feat = video_encoder.encode(video_path)
                if not isinstance(feat, torch.Tensor):
                    feat = torch.tensor(feat)
                if feat.dim() == 2:
                    feat = feat.squeeze(0)
                video_features[vid_id] = feat.detach().cpu()
            except Exception as e:
                print(f"\nCould not read {vid_id}: {e}")
        else:
            missing_vids.append(vid_id)

    # 5. Save
    print(f"\nExtracted features for {len(video_features)} videos.")
    if missing_vids:
        print(f"Note: {len(missing_vids)} videos were in the CSV but not found in folders.")
    
    print(f"Saving tiny cache file to {OUTPUT_FILE}...")
    torch.save(video_features, OUTPUT_FILE)
    print(f"DONE! 🎉 You can now upload {OUTPUT_FILE} to Google Drive.")
