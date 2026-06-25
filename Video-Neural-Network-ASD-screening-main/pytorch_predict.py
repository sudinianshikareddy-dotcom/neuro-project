"""
Autism ASD vs TD Predictor — PyTorch VGG16 + Bidirectional LSTM
Run after pytorch_train.py has completed.
Usage:
    python pytorch_predict.py                         # runs on test set
    python pytorch_predict.py path/to/video.mp4       # single video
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

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(os.path.dirname(__file__), 'very_large_data', 'autism_data')
MODEL_DIR   = os.path.join(os.path.dirname(__file__), 'models', 'autism_data')
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_FRAMES  = 15
FRAME_INTERVAL = 1000   # ms
MAX_VIDEOS  = 700   # Cap test size for quick evaluation


# ─── VGG16 EXTRACTOR ─────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

def build_vgg16_extractor():
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    extractor = nn.Sequential(vgg.features, vgg.avgpool, nn.Flatten())
    extractor.eval().to(DEVICE)
    return extractor

def extract_features(extractor, video_path):
    cap = cv2.VideoCapture(video_path)
    tensors = []
    for count in range(MAX_FRAMES):
        cap.set(cv2.CAP_PROP_POS_MSEC, count * FRAME_INTERVAL)
        ok, frame = cap.read()
        if not ok:
            break
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tensors.append(transform(pil))
    cap.release()
    if not tensors:
        return None
    batch = torch.stack(tensors).to(DEVICE)
    with torch.no_grad():
        return extractor(batch).cpu().numpy()   # [N, 25088]

# ─── SIMPLIFIED CLASSIFIER ───────────────────────────────────────────────────────
class VGG16BiLSTMClassifier(nn.Module):
    """
    Must match the architecture defined in pytorch_train.py exactly.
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

    def forward(self, x):
        # Pool frames -> single vector -> FC classifier
        features = x.mean(dim=1)           # [batch, input_dim]
        return self.classifier(features)

def pad_or_truncate(feat, expected_frames):
    n = feat.shape[0]
    if n >= expected_frames:
        return feat[:expected_frames]
    pad = np.zeros((expected_frames - n, feat.shape[1]), dtype=np.float32)
    return np.vstack([feat, pad])

# ─── LOAD CONFIG + MODEL ────────────────────────────────────────────────────────────
def load_model():
    cfg_path = os.path.join(MODEL_DIR, 'vgg16_bilstm_config.npy')
    wt_path  = os.path.join(MODEL_DIR, 'vgg16_bilstm_best.pt')

    if not os.path.exists(cfg_path):
        print("ERROR: Config not found. Run pytorch_train.py first.")
        sys.exit(1)
    if not os.path.exists(wt_path):
        print("ERROR: Weights not found. Run pytorch_train.py first.")
        sys.exit(1)

    config   = np.load(cfg_path, allow_pickle=True).item()
    classes  = config['classes']
    input_dim       = config['input_dim']
    hidden_units    = config['hidden_units']
    num_classes     = config['num_classes']
    expected_frames = config['expected_frames']

    model = VGG16BiLSTMClassifier(input_dim, hidden_units, num_classes)
    model.load_state_dict(torch.load(wt_path, map_location=DEVICE))
    model.eval().to(DEVICE)
    return model, classes, expected_frames

# ─── PREDICT SINGLE VIDEO ────────────────────────────────────────────────────
def predict_single(extractor, model, classes, expected_frames, video_path):
    feats = extract_features(extractor, video_path)
    if feats is None:
        return "ERROR: could not read video"
    feats = pad_or_truncate(feats, expected_frames).astype(np.float32)
    x     = torch.tensor(feats[np.newaxis]).to(DEVICE)   # [1, seq, feat]
    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred   = int(logits.argmax(1).cpu())
    label = classes[pred]
    confidence = probs[pred] * 100
    return label, confidence, {c: f"{p*100:.1f}%" for c, p in zip(classes, probs)}

# ─── MAIN ────────────────────────────────────────────────────────────────────
def main():
    extractor = build_vgg16_extractor()
    model, classes, expected_frames = load_model()
    print(f"Model loaded. Classes: {classes}, Expected frames: {expected_frames}\n")

    # Single video mode
    if len(sys.argv) > 1:
        # Get the last argument as the video path to handle '--video path' usage
        vpath = sys.argv[-1]
        result = predict_single(extractor, model, classes, expected_frames, vpath)
        
        if isinstance(result, str):
            print(result)
            return
            
        label, conf, probs = result
        print(f"Video: {os.path.basename(vpath)}")
        print(f"Prediction : {label} ({conf:.1f}% confidence)")
        print(f"Class probs: {probs}")
        return

    # Batch test-set mode: scan DATA_DIR for all videos
    print("--- Running on full dataset ---")
    correct, total = 0, 0

    for cls in sorted(os.listdir(DATA_DIR)):
        cls_dir = os.path.join(DATA_DIR, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith('.mp4'):
                continue
            vpath = os.path.join(cls_dir, fname)
            result = predict_single(extractor, model, classes, expected_frames, vpath)
            if isinstance(result, str):
                continue
            label, conf, probs = result
            is_correct = (label == cls)
            correct   += int(is_correct)
            total     += 1
            status = "✓" if is_correct else "✗"
            if total >= MAX_VIDEOS:
                break
        if total >= MAX_VIDEOS:
            break

    if total > 0:
        print(f"\n=== Accuracy: {correct}/{total} = {correct/total*100:.2f}% ===")

if __name__ == '__main__':
    main()
