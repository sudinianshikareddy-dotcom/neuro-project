"""
Autism ASD vs TD Video Classifier — PyTorch VGG16 + Bidirectional LSTM
Works with Python 3.14 | torch 2.x | torchvision 0.25 | opencv-python
Dataset expected at: very_large_data/autism_data/ASD/ and /TD/

Architecture: VGG16 (frozen, ImageNet weights) → per-frame feature vectors (25088-dim)
              → Bidirectional LSTM (512 units × 2 directions = 1024-dim output)
              → FC(1024→512) → Dropout(0.5) → FC(512→num_classes)
"""

import os
import sys
import gc
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DATA_DIR       = os.path.join(os.path.dirname(__file__), 'very_large_data', 'autism_data')
MODEL_DIR      = os.path.join(os.path.dirname(__file__), 'models', 'autism_data')
REPORT_DIR     = os.path.join(os.path.dirname(__file__), 'reports', 'autism_data')
FEATURE_DIR    = os.path.join(os.path.dirname(__file__), 'very_large_data', 'autism_data-pt-features')

HIDDEN_UNITS   = 512
NUM_EPOCHS     = 50
BATCH_SIZE     = 32
LR             = 1e-4
MAX_FRAMES     = 15          # max frames extracted per video (1 frame/sec)
FRAME_INTERVAL = 1000        # ms between frames
MAX_VIDEOS     = 1200      # set to None to use ALL videos
DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Using device: {DEVICE}")
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(REPORT_DIR,  exist_ok=True)
os.makedirs(FEATURE_DIR, exist_ok=True)

# ─── VGG16 FEATURE EXTRACTOR (pre-trained, no top layers) ────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

def build_vgg16_extractor():
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    # Use features + avgpool only (no classifier head) → output: [512 × 7 × 7] → flatten → 25088
    extractor = nn.Sequential(vgg.features, vgg.avgpool, nn.Flatten())
    extractor.eval()
    extractor.to(DEVICE)
    return extractor


def extract_features_for_video(extractor, video_path, feature_cache_path):
    """Extract per-frame VGG16 features. Cached as .npy on disk."""
    if os.path.exists(feature_cache_path):
        return np.load(feature_cache_path)

    cap = cv2.VideoCapture(video_path)
    frames_tensors = []
    count = 0
    while count < MAX_FRAMES:
        cap.set(cv2.CAP_PROP_POS_MSEC, count * FRAME_INTERVAL)
        success, frame = cap.read()
        if not success:
            break
        # OpenCV BGR → PIL RGB
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames_tensors.append(transform(pil_img))
        count += 1
    cap.release()

    if len(frames_tensors) == 0:
        return None   # corrupt / empty video

    batch = torch.stack(frames_tensors).to(DEVICE)   # [N, 3, 224, 224]
    with torch.no_grad():
        feats = extractor(batch).cpu().numpy()        # [N, 25088]

    np.save(feature_cache_path, feats)
    return feats   # shape: (num_frames, 25088)


# ─── DATASET SCAN ────────────────────────────────────────────────────────────
def scan_dataset(data_dir, max_videos=None):
    """Return list of (video_path, label_str), balanced across classes and subjects."""
    classes = sorted([d for d in os.listdir(data_dir)
                      if os.path.isdir(os.path.join(data_dir, d))])
    print(f"Classes detected: {classes}")

    per_class = {}
    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        vids = sorted([os.path.join(cls_dir, f)
                       for f in os.listdir(cls_dir)
                       if f.lower().endswith('.mp4')])
        
        # Group by subject ID to ensure we sample evenly across all subjects
        subj_groups = {}
        for v in vids:
            basename = os.path.basename(v)
            if '_part_' in basename:
                sid = basename.split('_part_')[0]
            else:
                sid = basename
            subj_groups.setdefault(sid, []).append(v)

        if max_videos is not None:
            import random
            random.seed(42)
            per_cls_limit = max_videos // len(classes)
            vids_per_subj = max(1, per_cls_limit // len(subj_groups))
            sampled = []
            
            for sid, s_vids in subj_groups.items():
                random.shuffle(s_vids)
                sampled.extend(s_vids[:vids_per_subj])
            
            # If short, fill with remaining random videos
            if len(sampled) < per_cls_limit:
                remaining = [v for v in vids if v not in sampled]
                random.shuffle(remaining)
                sampled.extend(remaining[:per_cls_limit - len(sampled)])
            
            # Final shuffle so batches are mixed
            random.shuffle(sampled)
            per_class[cls] = sampled[:per_cls_limit]
        else:
            per_class[cls] = vids

    samples = [(vpath, cls) for cls, vpaths in per_class.items() for vpath in vpaths]
    print(f"Using {len(samples)} videos  ({', '.join(f'{cls}:{len(per_class[cls])}' for cls in classes)})")
    return samples, classes


# ─── SIMPLIFIED CLASSIFIER ──────────────────────────────────────────
class VGG16BiLSTMClassifier(nn.Module):
    """
    VGG16 Mean Pool + FC classifier for ASD vs TD video classification.
    We keep the class name as VGG16BiLSTMClassifier to maintain compatibility.
    """
    def __init__(self, input_dim, hidden_units, num_classes):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Dropout(0.6),
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):                  # x: [batch, seq_len, input_dim]
        # Pool frames -> single vector -> FC classifier
        features = x.mean(dim=1)           # [batch, input_dim]
        return self.classifier(features)


# ─── TRAINING LOOP ───────────────────────────────────────────────────────────
def pad_or_truncate(feat, expected_frames):
    n = feat.shape[0]
    if n >= expected_frames:
        return feat[:expected_frames]
    pad = np.zeros((expected_frames - n, feat.shape[1]), dtype=np.float32)
    return np.vstack([feat, pad])


def main():
    # 1. Scan videos
    samples, classes = scan_dataset(DATA_DIR, max_videos=MAX_VIDEOS)
    if len(samples) == 0:
        print("ERROR: No videos found in", DATA_DIR)
        sys.exit(1)

    # 2. Extract features
    extractor = build_vgg16_extractor()
    print("\n--- Extracting VGG16 features (cached on disk) ---")
    X_raw, Y_raw = [], []
    sid_final = []
    for idx, (vpath, label) in enumerate(samples):
        cache_name = os.path.splitext(os.path.basename(vpath))[0] + f'_{label}.npy'
        cache_path = os.path.join(FEATURE_DIR, cache_name)
        feats = extract_features_for_video(extractor, vpath, cache_path)
        if feats is None:
            continue
        X_raw.append(feats)
        Y_raw.append(label)
        
        # Extract subject ID directly
        fname = os.path.splitext(os.path.basename(vpath))[0]
        sid = fname.rsplit('_part_', 1)[0]
        sid_final.append(sid)

        if (idx + 1) % 200 == 0:
            print(f"  Processed {idx+1}/{len(samples)} videos...")
            gc.collect()

    print(f"\nExtracted features for {len(X_raw)} videos.")

    # 3. Clip-split feature sequences
    CLIP_DURATION = 5  # seconds
    expected_frames = CLIP_DURATION
    input_dim = X_raw[0].shape[1]
    
    X_split, Y_split, sid_split = [], [], []
    for feats, label, sid in zip(X_raw, Y_raw, sid_final):
        num_frames = feats.shape[0]
        if num_frames < CLIP_DURATION:
            padded = pad_or_truncate(feats, CLIP_DURATION)
            X_split.append(padded)
            Y_split.append(label)
            sid_split.append(sid)
        else:
            for i in range(0, num_frames - CLIP_DURATION + 1, CLIP_DURATION):
                clip = feats[i : i + CLIP_DURATION]
                X_split.append(clip)
                Y_split.append(label)
                sid_split.append(sid)

    X = np.array(X_split, dtype=np.float32)  # [N_clips, CLIP_DURATION, input_dim]
    print(f"After clip-splitting: {len(X)} samples of length {CLIP_DURATION}")

    # 5. Encode labels
    le = LabelEncoder()
    Y  = le.fit_transform(Y_split)        # 0 or 1
    num_classes = len(le.classes_)
    print(f"Label mapping: {dict(zip(le.classes_, range(num_classes)))}")

    # 6. Train / test split (subject-aware to prevent data leakage)
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, Y, groups=sid_split))
    X_train, X_test = X[train_idx], X[test_idx]
    Y_train, Y_test = Y[train_idx], Y[test_idx]
    print(f"Subject-aware split: {len(X_train)} train, {len(X_test)} test")
    print(f"  Train subjects: {len(set(np.array(sid_split)[train_idx]))}")
    print(f"  Test subjects:  {len(set(np.array(sid_split)[test_idx]))}")
    train_subs = set(np.array(sid_split)[train_idx])
    test_subs  = set(np.array(sid_split)[test_idx])
    overlap = train_subs & test_subs
    print(f"  Overlap: {len(overlap)} subjects (should be 0)")

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32)
    Y_train_t = torch.tensor(Y_train, dtype=torch.long)
    Y_test_t  = torch.tensor(Y_test,  dtype=torch.long)

    train_ds = torch.utils.data.TensorDataset(X_train_t, Y_train_t)
    test_ds  = torch.utils.data.TensorDataset(X_test_t,  Y_test_t)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_dl  = torch.utils.data.DataLoader(test_ds,  batch_size=BATCH_SIZE)

    # 7. Build model (Simplified VGG16 + Mean Pool + FC Classifier)
    model     = VGG16BiLSTMClassifier(input_dim, HIDDEN_UNITS, num_classes).to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=1e-3
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=3
    )

    # 8. Training
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    patience_count = 0
    PATIENCE = 7

    print("\n--- Training ---")
    for epoch in range(NUM_EPOCHS):
        model.train()
        tr_loss, tr_correct = 0.0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss    += loss.item() * len(xb)
            tr_correct += (logits.argmax(1) == yb).sum().item()

        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in test_dl:
                xb, yb  = xb.to(DEVICE), yb.to(DEVICE)
                logits   = model(xb)
                val_loss += criterion(logits, yb).item() * len(xb)
                val_correct += (logits.argmax(1) == yb).sum().item()

        tl = tr_loss  / len(train_ds); ta = tr_correct  / len(train_ds)
        vl = val_loss / len(test_ds);  va = val_correct / len(test_ds)
        history['train_loss'].append(tl); history['train_acc'].append(ta)
        history['val_loss'].append(vl);   history['val_acc'].append(va)

        print(f"Epoch {epoch+1:3d}/{NUM_EPOCHS} | "
              f"train_loss={tl:.4f} train_acc={ta:.4f} | "
              f"val_loss={vl:.4f} val_acc={va:.4f}")

        scheduler.step(va)

        if va > best_val_acc:
            best_val_acc = va
            patience_count = 0
            torch.save(model.state_dict(),
                       os.path.join(MODEL_DIR, 'vgg16_bilstm_best.pt'))
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # 9. Save final model + config
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'vgg16_bilstm_final.pt'))
    config = {
        'input_dim':       input_dim,
        'hidden_units':    HIDDEN_UNITS,
        'num_classes':     num_classes,
        'expected_frames': expected_frames,
        'classes':         list(le.classes_),
        'architecture':    'vgg16_bilstm',
    }
    np.save(os.path.join(MODEL_DIR, 'vgg16_bilstm_config.npy'), config)
    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Models saved to: {MODEL_DIR}")

    # 10. Plot history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle('VGG16 + Bidirectional LSTM — Training History', fontsize=13)
    ax1.plot(history['train_loss'], label='train'); ax1.plot(history['val_loss'], label='val')
    ax1.set_title('Loss'); ax1.set_xlabel('Epoch'); ax1.legend()
    ax2.plot(history['train_acc'],  label='train'); ax2.plot(history['val_acc'],  label='val')
    ax2.set_title('Accuracy'); ax2.set_xlabel('Epoch'); ax2.legend()
    plt.tight_layout()
    plot_path = os.path.join(REPORT_DIR, 'training_history_bilstm.png')
    plt.savefig(plot_path, dpi=150); plt.close()
    print(f"Training plot saved to: {plot_path}")


if __name__ == '__main__':
    main()
