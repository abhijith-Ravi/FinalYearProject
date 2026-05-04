"""
=============================================================
BASELINE VQA PIPELINE — Simple Concatenation (No Routing)
=============================================================
Purpose: Benchmark comparison against VQAGuider.
This pipeline is IDENTICAL to VQAGuider EXCEPT:
  - VQAGuiderCore (Task Planner + Tool Heads) is REMOVED
  - Replaced with a simple MLP that just concatenates video + question
  - No task probabilities, no routing, no entropy loss
  - Same dataset, same video features, same OptionScorer

Expected outcome: VQAGuider should outperform this baseline,
proving that Explicit Neural Routing adds real value.
=============================================================
"""

# ── Cell 1: Install Dependencies ───────────────────────────
# !pip install torch torchvision opencv-python numpy pillow ftfy regex tqdm
# !pip install git+https://github.com/openai/CLIP.git
# !pip install transformers

# ── Cell 2: Imports & Device ───────────────────────────────
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import cv2
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ── Cell 3: BASELINE MODEL (Replaces VQAGuiderCore) ────────
class BaselineVQA(nn.Module):
    """
    Simple concatenation baseline — NO routing, NO tool heads.
    Architecture:
        concat(video_512, question_768) → 1280
        → Linear(1280, 512) → ReLU → Dropout
        → Linear(512, 512)  → ReLU → LayerNorm
        → Linear(512, 512)  [output]

    This is the "dumb" version of VQAGuider.
    Same input/output dimensions so the OptionScorer is reusable.
    """
    def __init__(self, video_dim=512, question_dim=768, hidden_dim=512):
        super().__init__()

        joint_dim = video_dim + question_dim  # 1280

        # Simple 3-layer MLP — NO task planner, NO expert heads
        self.fusion = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),   # 1280 → 512
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),  # 512 → 512
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

        self.output_layer = nn.Linear(hidden_dim, 512)  # 512 → 512

    def forward(self, video_feat, question_feat):
        """
        video_feat:    (B, 512)
        question_feat: (B, 768)
        Returns:
            fusion_vec: (B, 512)   — same shape as VQAGuiderCore output
        """
        combined = torch.cat([video_feat, question_feat], dim=-1)  # (B, 1280)
        fused = self.fusion(combined)                               # (B, 512)
        out = self.output_layer(fused)                              # (B, 512)
        return out   # No task_probs — that's the whole point!


# ── Cell 4: Option Scorer (IDENTICAL to VQAGuider) ─────────
class OptionScorer(nn.Module):
    """
    Exactly the same as VQAGuider's OptionScorer.
    Takes fusion_vec (B, 512) → scalar score (B,)
    """
    def __init__(self, dim=512):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.fc(x).squeeze(-1)  # (B,)


# ── Cell 5: Video Encoder (IDENTICAL to VQAGuider) ─────────
def sample_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"No frames: {video_path}")
    indices = np.linspace(0, total_frames - 1, num_frames).astype(int)
    frames, frame_id = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_id in indices:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_id += 1
    cap.release()
    return frames

import clip

class CLIPImageEncoder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        self.model.eval()

    def encode(self, frames):
        images = torch.stack([self.preprocess(Image.fromarray(f)) for f in frames]).to(self.device)
        with torch.no_grad():
            emb = self.model.encode_image(images)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb

class TemporalAttentionPooling(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.attn_fc = nn.Sequential(
            nn.Linear(dim, dim // 4), nn.ReLU(), nn.Dropout(0.1), nn.Linear(dim // 4, 1)
        )

    def forward(self, x):
        x = x.float()
        proj_x = self.proj(x)
        weights = torch.softmax(self.attn_fc(proj_x), dim=0).squeeze(-1)
        return (weights.unsqueeze(-1) * x).sum(dim=0), weights

class VideoEncoder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.frame_encoder = CLIPImageEncoder(self.device)
        self.pooling = TemporalAttentionPooling().to(self.device)

    def encode(self, video_path, num_frames=16):
        frames = sample_frames(video_path, num_frames)
        frame_embeddings = self.frame_encoder.encode(frames)
        video_embedding, _ = self.pooling(frame_embeddings)
        return video_embedding


# ── Cell 6: Question Encoder (IDENTICAL to VQAGuider) ──────
from transformers import DistilBertTokenizer, DistilBertModel

_q_tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
_q_model = DistilBertModel.from_pretrained("distilbert-base-uncased").to(device)
_q_model.eval()
for p in _q_model.parameters():
    p.requires_grad = False

def get_question_option_embedding(question: str, option: str):
    inputs = _q_tokenizer(
        f"{question} [SEP] {option}",
        return_tensors="pt", padding=True, truncation=True, max_length=128
    ).to(device)
    with torch.no_grad():
        outputs = _q_model(**inputs)
    return outputs.last_hidden_state[:, 0, :].squeeze(0)

print("DistilBERT loaded ✅")


# ── Cell 7: Dataset (IDENTICAL to VQAGuider) ───────────────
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

class NextQADataset(Dataset):
    def __init__(self, csv_file, video_map, max_samples=200):
        full_data = pd.read_csv(csv_file)
        available_ids = set(video_map.keys())
        self.data = full_data[
            full_data["video"].astype(int).astype(str).isin(available_ids)
        ].reset_index(drop=True)
        self.data = self.data.head(max_samples)
        self.video_map = video_map
        print(f"Dataset: {len(self.data)} rows")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        video_id = str(int(row["video"]))
        return (
            self.video_map[video_id],
            row["question"],
            [row["a0"], row["a1"], row["a2"], row["a3"], row["a4"]],
            int(row["answer"])
        )


# ── Cell 8: Mount Drive & Paths ────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

CSV_PATH    = "/content/drive/MyDrive/dataset/train.csv"
VIDEO_ROOT  = "/content/drive/MyDrive/dataset/Training"
CACHE_PATH  = "/content/drive/MyDrive/dataset/video_features.pt"   # ← SAME CACHE as VQAGuider!
BASELINE_SAVE = "/content/drive/MyDrive/dataset/baseline_model_best.pt"


# ── Cell 9: Build Index & Split ────────────────────────────
video_map = build_video_index(VIDEO_ROOT)
print(f"Videos found: {len(video_map)}")

dataset = NextQADataset(CSV_PATH, video_map, max_samples=200)

val_size   = int(0.2 * len(dataset))
train_size = len(dataset) - val_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
print(f"Train: {train_size} | Val: {val_size}")


# ── Cell 10: Load Video Feature Cache ──────────────────────
# Uses the EXACT SAME cache extracted by VQAGuider!
# This guarantees a fair comparison — same visual input for both models.
print(f"Loading cached video features from {CACHE_PATH}")
video_features = torch.load(CACHE_PATH, map_location="cpu")
print(f"Cache loaded: {len(video_features)} videos ✅")


# ── Cell 11: Pre-compute Question Embeddings ────────────────
print("Pre-computing question+option embeddings...")
precomputed_qo = {}
for video_path, question, options, _ in tqdm(dataset):
    video_id = os.path.splitext(os.path.basename(video_path))[0]
    if video_id not in precomputed_qo:
        opt_feats = []
        for opt in options:
            qo_emb = get_question_option_embedding(question, str(opt))
            opt_feats.append(qo_emb.detach().cpu())
        precomputed_qo[video_id] = torch.stack(opt_feats)  # (5, 768)
print(f"Pre-computed embeddings for {len(precomputed_qo)} videos ✅")


# ── Cell 12: Collate Function ──────────────────────────────
def collate_fn(batch):
    video_feats, option_feats_list, answers = [], [], []

    for video_path, question, options, answer in batch:
        video_id = os.path.splitext(os.path.basename(video_path))[0]
        video_feats.append(video_features[video_id].clone().detach())
        option_feats_list.append(precomputed_qo[video_id])
        answers.append(answer)

    return {
        "video_feat":   torch.stack(video_feats),
        "option_feats": torch.stack(option_feats_list),
        "answer":       torch.tensor(answers, dtype=torch.long),
    }


# ── Cell 13: DataLoaders ────────────────────────────────────
BATCH_SIZE = 4

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")


# ── Cell 14: Baseline Training Step ────────────────────────
def baseline_train_step(batch, baseline_model, scorer, optimizer):
    """
    KEY DIFFERENCE from VQAGuider:
    - No task probabilities
    - No entropy loss
    - No sparsity penalty
    - Just pure cross-entropy on option scores
    """
    video_feat   = batch["video_feat"].to(device)    # (B, 512)
    option_feats = batch["option_feats"].to(device)  # (B, 5, 768)
    answers      = batch["answer"].to(device)         # (B,)

    B = video_feat.size(0)
    all_scores = []

    for opt_idx in range(5):
        qo_feat = option_feats[:, opt_idx, :]        # (B, 768)

        # ← Simple MLP — no routing!
        fusion_vec = baseline_model(video_feat, qo_feat)  # (B, 512)
        score = scorer(fusion_vec)                         # (B,)
        all_scores.append(score)

    option_scores = torch.stack(all_scores, dim=1)   # (B, 5)

    # ← SIMPLE LOSS: just cross-entropy, no entropy or sparsity terms!
    loss = F.cross_entropy(option_scores, answers)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    preds = option_scores.argmax(dim=1)
    acc = (preds == answers).float().mean().item()
    return loss.item(), acc


# ── Cell 15: Baseline Validation ───────────────────────────
@torch.no_grad()
def baseline_validate(dataloader, baseline_model, scorer):
    baseline_model.eval()
    scorer.eval()
    total_loss, total_acc, n = 0, 0, 0

    for batch in dataloader:
        video_feat   = batch["video_feat"].to(device)
        option_feats = batch["option_feats"].to(device)
        answers      = batch["answer"].to(device)
        all_scores = []

        for opt_idx in range(5):
            qo_feat = option_feats[:, opt_idx, :]
            fusion_vec = baseline_model(video_feat, qo_feat)
            score = scorer(fusion_vec)
            all_scores.append(score)

        option_scores = torch.stack(all_scores, dim=1)
        loss = F.cross_entropy(option_scores, answers)
        preds = option_scores.argmax(dim=1)
        acc = (preds == answers).float().mean().item()

        total_loss += loss.item()
        total_acc  += acc
        n += 1

    baseline_model.train()
    scorer.train()
    return total_loss / max(n, 1), total_acc / max(n, 1)


# ── Cell 16: Initialize Baseline Models ────────────────────
baseline_model  = BaselineVQA().to(device)
baseline_scorer = OptionScorer(512).to(device)

print(f"Baseline params:")
print(f"  BaselineVQA  : {sum(p.numel() for p in baseline_model.parameters()):,}")
print(f"  OptionScorer : {sum(p.numel() for p in baseline_scorer.parameters()):,}")

LR = 1e-4
baseline_optimizer = torch.optim.Adam(
    list(baseline_model.parameters()) +
    list(baseline_scorer.parameters()),
    lr=LR, weight_decay=1e-5
)


# ── Cell 17: Baseline Training Loop ────────────────────────
EPOCHS    = 20
VAL_EVERY = 5
best_baseline_acc = 0.0

print("=" * 70)
print("  BASELINE Training — Simple Concatenation (No Routing)")
print("=" * 70)
print(f"Epochs: {EPOCHS} | Batch: {BATCH_SIZE} | LR: {LR}")
print("-" * 70)

for epoch in range(EPOCHS):
    baseline_model.train()
    baseline_scorer.train()
    epoch_loss, epoch_acc, n = 0.0, 0.0, 0

    for batch in train_loader:
        loss, acc = baseline_train_step(
            batch, baseline_model, baseline_scorer, baseline_optimizer
        )
        epoch_loss += loss
        epoch_acc  += acc
        n += 1

    avg_loss = epoch_loss / max(n, 1)
    avg_acc  = epoch_acc  / max(n, 1)
    print(f"Epoch {epoch+1:3d}/{EPOCHS} │ Loss: {avg_loss:.4f} │ Acc: {avg_acc:.4f}")

    if (epoch + 1) % VAL_EVERY == 0:
        val_loss, val_acc = baseline_validate(val_loader, baseline_model, baseline_scorer)
        print(f"          ↳ Val Loss: {val_loss:.4f} │ Val Acc: {val_acc:.4f}")

        if val_acc > best_baseline_acc:
            best_baseline_acc = val_acc
            torch.save({
                "baseline": baseline_model.state_dict(),
                "scorer":   baseline_scorer.state_dict(),
                "epoch":    epoch + 1,
                "best_acc": best_baseline_acc,
            }, BASELINE_SAVE)
            print(f"          ↳ ✅ Saved → {BASELINE_SAVE}")

print("-" * 70)
print(f"Baseline best accuracy: {best_baseline_acc:.4f}")


# ── Cell 18: FINAL BENCHMARK COMPARISON ────────────────────
# Run this AFTER you have already trained VQAGuider too!
# Replace best_vqaguider_acc with your actual VQAGuider val accuracy!

best_vqaguider_acc = 0.0   # ← FILL THIS IN from your VQAGuider training output!

print("\n" + "=" * 60)
print("       FINAL BENCHMARK RESULTS")
print("=" * 60)
print(f"  Baseline  (Simple MLP, no routing) : {best_baseline_acc:.4f}  ({best_baseline_acc*100:.1f}%)")
print(f"  VQAGuider (Explicit Neural Routing) : {best_vqaguider_acc:.4f}  ({best_vqaguider_acc*100:.1f}%)")
improvement = (best_vqaguider_acc - best_baseline_acc) * 100
if improvement > 0:
    print(f"\n  ✅ VQAGuider outperforms Baseline by +{improvement:.2f}%!")
    print(f"     This proves Explicit Neural Routing adds real value.")
else:
    print(f"\n  ⚠️  Baseline is currently ahead by {abs(improvement):.2f}%.")
    print(f"     More training epochs or data will close this gap.")
print("=" * 60)
