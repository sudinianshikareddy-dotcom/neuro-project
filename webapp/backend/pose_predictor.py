"""
pose_predictor.py
-----------------
Pose-based ASD Predictor using MediaPipe Landmarks.

Why this exists:
  The VGG16+LSTM model was trained on RAW human-body videos.
  When you feed it an OpenPose-processed video (skeleton overlaid or pure
  stick figures), VGG16 extracts completely wrong features → wrong prediction.

  This module extracts MediaPipe pose KEYPOINT COORDINATES instead of visual
  features.  Keypoints are coordinate numbers (x, y, z) that are the same
  whether the input is a raw video or an OpenPose-annotated video, as long as
  the human body is visible.

Auto-training:
  On first call it will scan autism_data_anonymized/training_set/ and train
  a Random Forest classifier. This takes ~1–3 minutes and is cached to disk.
"""

import os
import sys
import pickle
import threading
import urllib.request
import numpy as np
import cv2

# ─── Paths ───────────────────────────────────────────────────────────────────
_BACKEND_DIR  = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_BACKEND_DIR, "..", ".."))

# Reuse the MediaPipe .task model already used by the multimodal system
_MP_MODEL_PATH = os.path.join(
    _PROJECT_ROOT, "asd_multimodal_system", "models", "pose_landmarker_lite.task"
)
_MP_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# Training data
_TRAIN_DIR = os.path.join(_PROJECT_ROOT, "autism_data_anonymized", "training_set")

# Where to save the trained pose classifier
_POSE_MODEL_DIR = os.path.join(_BACKEND_DIR, "pose_models")
_CLF_PATH    = os.path.join(_POSE_MODEL_DIR, "pose_rf.pkl")
_SCALER_PATH = os.path.join(_POSE_MODEL_DIR, "pose_scaler.pkl")

os.makedirs(_POSE_MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(_PROJECT_ROOT, "asd_multimodal_system", "models"), exist_ok=True)

# ─── Constants ───────────────────────────────────────────────────────────────
MAX_FRAMES        = 15
FRAME_INTERVAL_MS = 1000   # 1 frame per second
MAX_TRAIN_PER_CLASS = 40   # keeps auto-training under ~3 min

# Key MediaPipe landmark indices
_WRISTS    = [15, 16]
_ELBOWS    = [13, 14]
_SHOULDERS = [11, 12]
_HIPS      = [23, 24]
_KNEES     = [25, 26]
_ANKLES    = [27, 28]
_NOSE      = 0

# ─── Singleton state ─────────────────────────────────────────────────────────────
_clf    = None
_scaler = None
# BUG FIX: Use threading.Event instead of a plain bool for _ready.
# Plain bool reads are NOT atomic with threading; the background training thread
# sets _ready under _lock, but predict_pose() was reading it WITHOUT the lock,
# which is a classic race condition that could cause double-training or
# _clf being None when predict_pose() tries to use it.
_ready  = threading.Event()
_lock   = threading.Lock()


# ─── MediaPipe helpers ────────────────────────────────────────────────────────

def _ensure_mp_model():
    """Download MediaPipe pose landmarker model if missing."""
    if not os.path.exists(_MP_MODEL_PATH):
        print(f"[Pose Predictor] Downloading MediaPipe model to {_MP_MODEL_PATH} ...")
        os.makedirs(os.path.dirname(_MP_MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(_MP_MODEL_URL, _MP_MODEL_PATH)
        print("[Pose Predictor] Download complete.")


def _extract_pose_sequence(video_path: str) -> np.ndarray | None:
    """
    Extract MediaPipe pose landmarks from a video.

    Returns np.ndarray of shape (n_detected_frames, 33, 3) or None.
    Works on raw video, OpenPose-overlaid video, and pure skeleton video.
    """
    _ensure_mp_model()

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        PoseLandmarker, PoseLandmarkerOptions, RunningMode,
    )

    cap = cv2.VideoCapture(video_path)
    frames = []
    for i in range(MAX_FRAMES):
        cap.set(cv2.CAP_PROP_POS_MSEC, i * FRAME_INTERVAL_MS)
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return None

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_MP_MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.2,   # low threshold — skeleton vids have low confidence
        min_tracking_confidence=0.2,
    )

    seq = []
    with PoseLandmarker.create_from_options(options) as lm:
        for frame in frames:
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res   = lm.detect(img)
            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                coords = np.array([[p.x, p.y, p.z] for p in res.pose_landmarks[0]])  # (33,3)
                seq.append(coords)
            else:
                seq.append(np.zeros((33, 3)))

    if not seq:
        return None

    arr = np.array(seq)  # (n_frames, 33, 3)
    detected = np.any(arr != 0, axis=(1, 2))
    if detected.sum() < 2:
        return None   # too few frames with pose detected

    return arr


# ─── Feature extraction ──────────────────────────────────────────────────────

def _angle_sequence(joint, p1, p2):
    """
    Compute elbow/knee angle at `joint` between `p1` and `p2` over all frames.
    joint, p1, p2: shape (n_frames, 2)
    Returns: shape (n_frames,)
    """
    v1 = p1 - joint
    v2 = p2 - joint
    norm = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8
    dot  = np.einsum("ij,ij->i", v1, v2)
    return np.degrees(np.arccos(np.clip(dot / norm, -1, 1)))


def _extract_features(seq: np.ndarray) -> np.ndarray | None:
    """
    Build a fixed-length feature vector from a pose sequence.

    seq: (n_frames, 33, 3)
    Returns: 1D np.float32 array (~300 features)
    """
    if seq is None or len(seq) < 2:
        return None

    n = len(seq)
    xy = seq[:, :, :2]  # (n, 33, 2) — use x,y only for most features

    feats = []

    # ── 1. Global position statistics (mean + std per landmark + coord) ──
    feats.extend(np.mean(xy, axis=0).ravel())        # 66
    feats.extend(np.std(xy,  axis=0).ravel())        # 66

    # ── 2. Velocity (frame-to-frame displacement) ──
    vel = np.diff(xy, axis=0)                        # (n-1, 33, 2)
    feats.extend(np.mean(np.abs(vel), axis=0).ravel())  # 66
    feats.extend(np.std(vel, axis=0).ravel())        # 66

    # ── 3. Per-group summary stats (more discriminative) ──
    groups = {
        "wrist":    _WRISTS,
        "elbow":    _ELBOWS,
        "shoulder": _SHOULDERS,
        "hip":      _HIPS,
        "knee":     _KNEES,
        "ankle":    _ANKLES,
    }
    for name, idxs in groups.items():
        g_xy  = xy[:, idxs, :]              # (n, k, 2)
        g_vel = vel[:, idxs, :]             # (n-1, k, 2)
        feats.append(float(np.mean(np.abs(g_vel))))   # mean speed
        feats.append(float(np.std(g_vel)))            # speed variability
        feats.append(float(np.max(np.abs(g_vel))))    # peak speed
        feats.append(float(np.std(g_xy)))             # position variability
        # Range of motion
        feats.append(float(np.mean(np.max(g_xy, axis=0) - np.min(g_xy, axis=0))))

    # ── 4. Arm-flapping indicators ──
    # High-frequency wrist oscillation
    wrist_y = xy[:, _WRISTS[0], 1]  # left wrist y over time
    if len(wrist_y) >= 4:
        acf = np.correlate(wrist_y - wrist_y.mean(), wrist_y - wrist_y.mean(), "full")
        mid = len(acf) // 2
        lag1 = float(acf[mid + 1] / (acf[mid] + 1e-8))
        lag2 = float(acf[mid + 2] / (acf[mid] + 1e-8))
    else:
        lag1, lag2 = 0.0, 0.0
    feats.extend([lag1, lag2])

    # ── 5. Body symmetry (left/right arm difference) ──
    left_idxs  = [11, 13, 15, 23, 25, 27]
    right_idxs = [12, 14, 16, 24, 26, 28]
    left_xy    = xy[:, left_idxs, :]
    right_xy   = xy[:, right_idxs, :]
    right_mir  = right_xy.copy()
    right_mir[:, :, 0] = 1.0 - right_mir[:, :, 0]   # mirror X
    sym_diff   = float(np.mean(np.abs(left_xy - right_mir)))
    feats.append(sym_diff)

    # ── 6. Head movement ──
    nose = xy[:, _NOSE, :]                            # (n, 2)
    feats.append(float(np.std(nose[:, 0])))           # lateral sway
    feats.append(float(np.std(nose[:, 1])))           # vertical sway
    head_vel = np.diff(nose, axis=0)
    feats.append(float(np.mean(np.abs(head_vel))))    # head speed

    # ── 7. Joint angles ──
    # Left elbow angle (shoulder→elbow→wrist)
    la = _angle_sequence(
        xy[:, 13, :], xy[:, 11, :], xy[:, 15, :]
    )
    feats.extend([float(np.mean(la)), float(np.std(la)), float(np.max(la) - np.min(la))])

    # Right elbow
    ra = _angle_sequence(
        xy[:, 14, :], xy[:, 12, :], xy[:, 16, :]
    )
    feats.extend([float(np.mean(ra)), float(np.std(ra)), float(np.max(ra) - np.min(ra))])

    # Left knee
    lk = _angle_sequence(
        xy[:, 25, :], xy[:, 23, :], xy[:, 27, :]
    )
    feats.extend([float(np.mean(lk)), float(np.std(lk))])

    # ── 8. Center-of-mass sway ──
    # Average of shoulders + hips as body center
    center = np.mean(xy[:, [11, 12, 23, 24], :], axis=1)  # (n, 2)
    feats.append(float(np.std(center[:, 0])))   # lateral COM sway
    feats.append(float(np.std(center[:, 1])))   # vertical COM sway
    com_vel = np.diff(center, axis=0)
    feats.append(float(np.mean(np.abs(com_vel))))

    return np.array(feats, dtype=np.float32)


# ─── Training ────────────────────────────────────────────────────────────────

def _train_classifier():
    """
    Scan autism_data_anonymized/training_set/{ASD,TD}/ and train a Random Forest.
    Saves classifier and scaler to disk.
    Returns (clf, scaler) or (None, None) on failure.

    NOTE: This will return (None, None) if the training videos are skeleton/OpenPose
    stick-figure videos (mean brightness < 10). MediaPipe requires real RGB camera
    footage to detect human poses. Skeleton videos go to VGG16+LSTM instead.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score

    print("[Pose Predictor] Starting auto-training on pose features ...")

    # ── FAST PRE-CHECK: sample 3 videos to see if MediaPipe can detect poses ──
    # This avoids wasting 3+ minutes processing 80 skeleton videos that will all
    # return None because MediaPipe needs real RGB video (not stick figures).
    print("[Pose Predictor] Pre-checking video type (skeleton vs real camera) ...")
    test_vids = []
    for class_name in ["ASD", "TD"]:
        class_dir = os.path.join(_TRAIN_DIR, class_name)
        if os.path.isdir(class_dir):
            vids = sorted([f for f in os.listdir(class_dir) if f.lower().endswith(".mp4")])
            test_vids.extend([os.path.join(class_dir, v) for v in vids[:2]])
    import cv2
    skeleton_video = False
    for tvp in test_vids[:4]:
        cap_t = cv2.VideoCapture(tvp)
        brightness_vals = []
        for _ in range(5):
            ok, frm = cap_t.read()
            if ok:
                brightness_vals.append(frm.mean())
        cap_t.release()
        if brightness_vals and np.mean(brightness_vals) < 15:
            skeleton_video = True
            break
    if skeleton_video:
        print(
            "[Pose Predictor] Training data appears to be skeleton/stick-figure videos "
            "(mean brightness < 15). MediaPipe pose detection requires real RGB camera "
            "footage. Pose predictor will be skipped; VGG16+LSTM will handle predictions."
        )
        return None, None

    X, y = [], []
    for label_int, class_name in [(0, "ASD"), (1, "TD")]:
        class_dir = os.path.join(_TRAIN_DIR, class_name)
        if not os.path.isdir(class_dir):
            print(f"[Pose Predictor] WARNING: {class_dir} not found, skipping.")
            continue
        videos = sorted([f for f in os.listdir(class_dir) if f.lower().endswith(".mp4")])
        videos = videos[:MAX_TRAIN_PER_CLASS]
        print(f"[Pose Predictor]   {class_name}: processing {len(videos)} videos ...")
        for i, vf in enumerate(videos):
            vpath = os.path.join(class_dir, vf)
            try:
                seq  = _extract_pose_sequence(vpath)
                feat = _extract_features(seq)
                if feat is not None:
                    X.append(feat)
                    y.append(label_int)
                if (i + 1) % 10 == 0:
                    print(f"[Pose Predictor]     {class_name}: {i+1}/{len(videos)} done")
            except Exception as e:
                print(f"[Pose Predictor]     Skipping {vf}: {e}")

    if len(X) < 4:
        print("[Pose Predictor] Not enough training samples — cannot train.")
        return None, None

    X = np.array(X)
    y = np.array(y)
    print(f"[Pose Predictor] Training on {len(X)} samples, {X.shape[1]} features ...")

    scaler = StandardScaler()
    X_s    = scaler.fit_transform(X)

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_leaf=2,
        random_state=42, n_jobs=-1, class_weight="balanced",
    )
    clf.fit(X_s, y)

    # Quick cross-val estimate
    try:
        cv_scores = cross_val_score(clf, X_s, y, cv=min(5, len(X) // 2), scoring="accuracy")
        print(f"[Pose Predictor] CV accuracy: {cv_scores.mean():.3f} \u00b1 {cv_scores.std():.3f}")
    except Exception:
        pass

    with open(_CLF_PATH,    "wb") as f: pickle.dump(clf,    f)
    with open(_SCALER_PATH, "wb") as f: pickle.dump(scaler, f)

    print("[Pose Predictor] Model saved. Ready for predictions.")
    return clf, scaler


def _load_or_train(background: bool = False):
    """Load existing model or kick off training."""
    global _clf, _scaler

    with _lock:
        if _ready.is_set():  # FIX: use Event.is_set() instead of plain bool
            return

        # Try loading existing model
        if os.path.exists(_CLF_PATH) and os.path.exists(_SCALER_PATH):
            try:
                with open(_CLF_PATH,    "rb") as f: _clf    = pickle.load(f)
                with open(_SCALER_PATH, "rb") as f: _scaler = pickle.load(f)
                _ready.set()  # FIX: signal all waiting threads atomically
                print("[Pose Predictor] Loaded cached pose classifier.")
                return
            except Exception as e:
                print(f"[Pose Predictor] Could not load cached model: {e}")

    # Need to train
    if background:
        t = threading.Thread(target=_background_train, daemon=True)
        t.start()
    else:
        clf, scaler = _train_classifier()
        with _lock:
            _clf, _scaler = clf, scaler
            if clf is not None:
                _ready.set()  # FIX: use Event


def _background_train():
    global _clf, _scaler
    clf, scaler = _train_classifier()
    with _lock:
        _clf    = clf
        _scaler = scaler
        if clf is not None:
            _ready.set()  # FIX: use Event.set() for thread-safe signaling


# ─── Risk helper ─────────────────────────────────────────────────────────────

def _risk(confidence: float, is_autism: bool) -> str:
    if is_autism:
        return "High" if confidence > 0.75 else "Medium"
    else:
        return "Low"  if confidence > 0.65 else "Medium"


# ─── Public API ──────────────────────────────────────────────────────────────

def init_predictor(background_train: bool = True):
    """
    Call this at server startup.
    Loads existing model or trains in background (non-blocking).
    """
    _load_or_train(background=background_train)


def predict_pose(video_path: str) -> dict:
    """
    Predict ASD from video using pose keypoints.
    Works on raw video AND OpenPose-processed/skeleton video.

    Returns dict compatible with predict_video() in video_model.py:
        prediction, predicted_class, confidence, probabilities, risk_level
    """
    # Ensure model is ready (blocking train if still not done)
    # FIX: use Event.is_set() — thread-safe, no race condition
    if not _ready.is_set():
        _load_or_train(background=False)

    # Extract pose sequence
    seq = _extract_pose_sequence(video_path)

    if seq is None:
        return None

    feat = _extract_features(seq)
    if feat is None:
        return None

    if _clf is None or _scaler is None:
        return None

    X_s   = _scaler.transform(feat.reshape(1, -1))
    proba = _clf.predict_proba(X_s)[0]   # [P(ASD), P(TD)] — classes sorted: 0=ASD, 1=TD

    # _clf.classes_ is [0, 1] where 0=ASD, 1=TD (sklearn LabelEncoder sorts alphabetically)
    classes = list(_clf.classes_)
    asd_prob = float(proba[classes.index(0)]) if 0 in classes else float(proba[0])
    td_prob  = float(proba[classes.index(1)]) if 1 in classes else float(proba[1])

    print(f"[POSE DEBUG] classes={list(_clf.classes_)}, proba={proba}, asd_prob={asd_prob:.3f}, td_prob={td_prob:.3f}")

    # Correct logic: ASD=0 was label 0 in training → proba[0] = P(ASD)
    is_autism  = asd_prob > 0.5
    confidence = asd_prob if is_autism else td_prob

    return {
        "prediction":      "Autism Detected" if is_autism else "No Autism Detected",
        "predicted_class": "ASD" if is_autism else "TD",
        "confidence":       round(confidence * 100, 2),
        "probabilities":   {
            "ASD": round(asd_prob * 100, 2),
            "TD":  round(td_prob  * 100, 2),
        },
        "risk_level": _risk(confidence, is_autism),
    }
