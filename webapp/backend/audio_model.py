"""
audio_model.py
Wraps the existing VGG16 Bidirectional LSTM audio classifier for use in the FastAPI backend.
Loads the trained model from audio-main/models/autism_audio/ and provides a simple predict interface.
"""

import os
import sys
import numpy as np
import librosa
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ─── Add the audio-main directory to the path so we can import the model class ──
AUDIO_MAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "audio-main"))
sys.path.insert(0, AUDIO_MAIN_DIR)

from recurrent_networks_audio import vgg16BidirectionalLSTMAudioClassifier

# ─── Path to pre-trained model weights ──────────────────────────────────────────
MODEL_DIR = os.path.join(AUDIO_MAIN_DIR, "models", "autism_audio")

# ─── Singleton model instance ───────────────────────────────────────────────────
_classifier = None


def _load_model():
    """Load the audio model once and cache it."""
    global _classifier
    if _classifier is not None:
        return _classifier

    config_path = vgg16BidirectionalLSTMAudioClassifier.get_config_file_path(MODEL_DIR)
    weights_path = vgg16BidirectionalLSTMAudioClassifier.get_weight_file_path(MODEL_DIR)

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Audio model config not found at {config_path}. "
            "Run 'python train_net.py' in audio-main/ first."
        )

    _classifier = vgg16BidirectionalLSTMAudioClassifier()
    _classifier.load_model(config_path, weights_path)
    print(f"[Audio Model] Loaded successfully from {MODEL_DIR}")
    return _classifier


def extract_audio_features(filepath: str) -> np.ndarray:
    """
    Extract multi-dimensional audio features from a WAV file.
    Features: MFCCs (150), chroma (12), mel spectrogram (128),
              spectral contrast (7), tonnetz (6) = 303 features per frame.
    Returns: np.ndarray of shape (num_frames, 303)

    BUG FIX: Use sr=22050 instead of sr=None.
    - Training used the default librosa sample rate (22050 Hz).
    - sr=None loads at native rate (can be 44100, 48000, 96000 Hz),
      which makes STFT/MFCC computation 2-4x slower AND can produce
      slightly different feature values from the training distribution.
    """
    sound, sr = librosa.load(filepath, sr=22050)  # FIX: was sr=None
    stft = np.abs(librosa.stft(sound))

    mfccs = librosa.feature.mfcc(y=sound, sr=sr, n_mfcc=150)
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    mel = librosa.feature.melspectrogram(y=sound, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(sound), sr=sr)

    # Align frame counts and concatenate
    min_frames = min(
        mfccs.shape[1], chroma.shape[1], mel.shape[1],
        contrast.shape[1], tonnetz.shape[1]
    )
    concat = np.concatenate(
        (
            mfccs[:, :min_frames],
            chroma[:, :min_frames],
            mel[:, :min_frames],
            contrast[:, :min_frames],
            tonnetz[:, :min_frames],
        ),
        axis=0,
    ).T  # → (num_frames, 303)
    return concat


def predict_audio(filepath: str) -> dict:
    """
    Run audio prediction on a single .wav file.
    Returns dict with prediction, confidence, and per-class probabilities.
    """
    classifier = _load_model()
    features = extract_audio_features(filepath)
    predicted_label, probs = classifier.predict(features)

    # Build probability dict for each class
    probabilities = {}
    for idx, prob in enumerate(probs):
        class_name = classifier.labels_idx2word[idx]
        probabilities[class_name] = float(prob)

    # Confidence is the probability of the predicted class
    confidence = float(probabilities.get(predicted_label, max(probs)))

    # Map to friendly labels
    is_autism = predicted_label.upper() == "AUTISM"

    return {
        "prediction": "Autism Detected" if is_autism else "No Autism Detected",
        "predicted_class": predicted_label,
        "confidence": round(confidence * 100, 2),
        "probabilities": {k: round(v * 100, 2) for k, v in probabilities.items()},
        "risk_level": _get_risk_level(confidence, is_autism),
    }


def _get_risk_level(confidence: float, is_autism: bool) -> str:
    """Determine risk level based on prediction and confidence."""
    if not is_autism:
        if confidence > 0.8:
            return "Low"
        elif confidence > 0.6:
            return "Medium"
        else:
            return "Medium"
    else:
        if confidence > 0.8:
            return "High"
        elif confidence > 0.6:
            return "Medium"
        else:
            return "Medium"
