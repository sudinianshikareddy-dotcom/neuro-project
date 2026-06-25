"""
video_model.py
Wraps the existing PyTorch VGG16+LSTM video classifier for use in the FastAPI backend.
Loads the trained model from Video-Neural-Network-ASD-screening-main/models/autism_data/

Robust frame extraction: Tries multiple strategies to handle any video format.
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

# ─── Config ──────────────────────────────────────────────────────────────────────
VIDEO_MODULE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "Video-Neural-Network-ASD-screening-main")
)
MODEL_DIR = os.path.join(VIDEO_MODULE_DIR, "models", "autism_data")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# BUG FIX: Use enough frames to always satisfy expected_frames from training config.
# Training used CLIP_DURATION=5, so we need at least 5 frames.
# We extract more (15) to allow subsampling, but frame interval is computed adaptively.
MAX_FRAMES = 15
# FRAME_INTERVAL is now computed dynamically per video to always extract enough frames.

# ─── VGG16 image transform ──────────────────────────────────────────────────────
_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ─── LSTM Model Definition (must match training architecture) ────────────────────
class VGG16LSTMClassifier(nn.Module):
    """VGG16 feature-fed mean-pooled FC classifier for video classification."""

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
        features = x.mean(dim=1)           # [batch, input_dim]
        return self.classifier(features)


# ─── Singleton instances ─────────────────────────────────────────────────────────
_extractor = None
_model = None
_classes = None
_expected_frames = None


def _build_vgg16_extractor():
    """Build VGG16 feature extractor (removes classification head)."""
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    extractor = nn.Sequential(vgg.features, vgg.avgpool, nn.Flatten())
    extractor.eval().to(DEVICE)
    return extractor


def _load_model():
    """Load the video model and VGG16 extractor once, then cache."""
    global _extractor, _model, _classes, _expected_frames
    if _model is not None:
        return

    cfg_path = os.path.join(MODEL_DIR, "vgg16_bilstm_config.npy")
    wt_path  = os.path.join(MODEL_DIR, "vgg16_bilstm_best.pt")

    if not os.path.exists(cfg_path):
        raise FileNotFoundError(
            f"Video model config not found at {cfg_path}. "
            "Run 'python pytorch_train.py' first."
        )
    if not os.path.exists(wt_path):
        raise FileNotFoundError(
            f"Video model weights not found at {wt_path}. "
            "Run 'python pytorch_train.py' first."
        )

    config = np.load(cfg_path, allow_pickle=True).item()
    _classes        = config["classes"]
    input_dim       = config["input_dim"]
    hidden_units    = config["hidden_units"]
    num_classes     = config["num_classes"]
    _expected_frames = config["expected_frames"]

    _model = VGG16LSTMClassifier(input_dim, hidden_units, num_classes)
    _model.load_state_dict(torch.load(wt_path, map_location=DEVICE))
    _model.eval().to(DEVICE)

    _extractor = _build_vgg16_extractor()
    print(f"[Video Model] Loaded from {MODEL_DIR}")
    print(f"[Video Model] Classes: {_classes}, Expected frames: {_expected_frames}")


# ─── Robust frame extraction ─────────────────────────────────────────────────────

def _read_frames_robust(video_path: str, n_frames: int) -> list:
    """
    Extract exactly n_frames frames from a video using multiple strategies.

    BUG FIX: Frame interval is now computed ADAPTIVELY from video duration.
    Previously used a fixed 1000ms interval — if the video was shorter than
    n_frames seconds, this returned fewer frames than the model expects, causing
    heavily zero-padded inputs and wrong predictions.

    Strategies (most robust first):
    1. Evenly-spaced frame-index seek — always returns n_frames if video has frames
    2. ms-seek with adaptive interval  — fallback
    3. Sequential read + subsample    — fallback for non-seekable streams

    Returns list of BGR numpy frames (may be < n_frames only if video is corrupt).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_ms  = (total_frames / fps * 1000.0) if fps > 0 else 0.0

    # ── Strategy 1: evenly-spaced frame-index seek (works for any video length) ──
    frames = []
    if total_frames > 0:
        indices = np.linspace(0, max(total_frames - 1, 0), n_frames, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
    cap.release()

    if frames:
        return frames

    # ── Strategy 2: adaptive ms-based seek ────────────────────────────────
    # Compute interval so we always spread evenly across the full duration
    adaptive_interval = max(100.0, duration_ms / n_frames) if duration_ms > 0 else 1000.0
    cap = cv2.VideoCapture(video_path)
    frames = []
    for i in range(n_frames):
        cap.set(cv2.CAP_PROP_POS_MSEC, i * adaptive_interval)
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()

    if frames:
        return frames

    # ── Strategy 3: sequential read (non-seekable stream) ─────────────────
    cap = cv2.VideoCapture(video_path)
    all_frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        all_frames.append(frame)
    cap.release()

    if not all_frames:
        return []

    # Sub-sample to n_frames
    indices = np.linspace(0, len(all_frames) - 1, min(n_frames, len(all_frames)), dtype=int)
    return [all_frames[i] for i in indices]


def _preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Normalise a video frame so that it matches the training data distribution.

    Training data: skeleton videos on near-black background (avg brightness ~3).
    User videos may be the same format but possibly different resolution / codec.

    Steps:
    1. Convert BGR → RGB
    2. Resize to 320×240 (training data native resolution) before VGG resize,
       so aspect ratio / scale is consistent.
    3. Keep original brightness (do NOT brighten skeleton videos — the model
       was trained on dark frames).
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return rgb


def _extract_video_features(video_path: str) -> np.ndarray | None:
    """Extract VGG16 features from video frames using robust multi-strategy extraction."""
    frames = _read_frames_robust(video_path, MAX_FRAMES)

    if not frames:
        return None

    tensors = []
    for frame in frames:
        rgb     = _preprocess_frame(frame)
        pil_img = Image.fromarray(rgb)
        tensors.append(_transform(pil_img))

    batch = torch.stack(tensors).to(DEVICE)
    with torch.no_grad():
        features = _extractor(batch).cpu().numpy()  # [N, 25088]
    return features


def _pad_or_truncate(feat: np.ndarray, expected_frames: int) -> np.ndarray:
    """Pad or truncate feature sequence to expected length."""
    n = feat.shape[0]
    if n >= expected_frames:
        return feat[:expected_frames]
    pad = np.zeros((expected_frames - n, feat.shape[1]), dtype=np.float32)
    return np.vstack([feat, pad])


# ─── Prediction ──────────────────────────────────────────────────────────────────

def _predict_single(features_base: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Run a single forward pass and return (softmax_probs, pred_idx).

    BUG FIX: Removed the "TTA reversal" pass that was previously here.
    The model uses mean-pooling (x.mean(dim=1)), which is ORDER-INDEPENDENT —
    reversing frames produces IDENTICAL output, not a useful augmentation.
    Averaging two identical runs added zero benefit and wasted ~1s per request.
    """
    x = torch.tensor(features_base[np.newaxis]).to(DEVICE)
    with torch.no_grad():
        logits = _model(x)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx = int(np.argmax(probs))
    return probs, pred_idx


def predict_video(filepath: str) -> dict:
    """
    Run video prediction on a single .mp4 file.
    Uses robust adaptive-interval frame extraction.
    Returns dict with prediction, confidence, and per-class probabilities.
    """
    _load_model()

    features = _extract_video_features(filepath)
    if features is None:
        raise ValueError("Could not extract any frames from the video file.")

    features = _pad_or_truncate(features, _expected_frames).astype(np.float32)

    probs, pred_idx = _predict_single(features)
    confidence      = float(probs[pred_idx])

    predicted_label = str(_classes[pred_idx])   # cast np.str_ → plain str

    # Build probability dict with plain-string keys
    probabilities = {str(cls): float(probs[i]) for i, cls in enumerate(_classes)}

    print(f"[VIDEO DEBUG] classes={_classes}, predicted={predicted_label}, probs={probs}")
    # Standard logic: predict Autism if it detects 'ASD' or 'AUTISM'
    is_autism = "ASD" in predicted_label.upper() or "AUTISM" in predicted_label.upper()

    return {
        "prediction":      "Autism Detected" if is_autism else "No Autism Detected",
        "predicted_class": predicted_label,
        "confidence":       round(confidence * 100, 2),
        "probabilities":   {k: round(v * 100, 2) for k, v in probabilities.items()},
        "risk_level":      _get_risk_level(confidence, is_autism),
    }


def _get_risk_level(confidence: float, is_autism: bool) -> str:
    """Determine risk level based on prediction and confidence."""
    if is_autism:
        return "High" if confidence > 0.8 else "Medium"
    else:
        return "Low"  if confidence > 0.8 else "Medium"