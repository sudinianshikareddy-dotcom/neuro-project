"""
predict_single.py
Run inference on a single .wav audio file.

Usage:
  python predict_single.py <path_to_audio.wav>

Example:
  python predict_single.py "../dataset/AUTISM/f1.wav"
"""

import sys
import os
import numpy as np
import librosa

# Suppress TF logs for cleaner terminal output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import warnings
warnings.filterwarnings('ignore')

from recurrent_networks_audio import vgg16BidirectionalLSTMAudioClassifier

# Where the trained model is saved by train_net.py
MODEL_DIR = './models/autism_audio'


# ─── Feature Extraction ───────────────────────────────────────────────────────
def extract_features(filepath):
    """
    Extract multi-dimensional audio features from a WAV file.
    Returns a 2D array: (num_frames, num_features).
    """
    print(f"Extracting features from: {filepath}")
    try:
        sound, sr = librosa.load(filepath, sr=None)
    except Exception as e:
        print(f"[ERROR] Could not load audio file: {e}")
        sys.exit(1)

    stft = np.abs(librosa.stft(sound))

    mfccs    = librosa.feature.mfcc(y=sound, sr=sr, n_mfcc=128)
    chroma   = librosa.feature.chroma_stft(S=stft, sr=sr)
    mel      = librosa.feature.melspectrogram(y=sound, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    tonnetz  = librosa.feature.tonnetz(y=librosa.effects.harmonic(sound), sr=sr)

    min_frames = min(mfccs.shape[1], chroma.shape[1], mel.shape[1],
                     contrast.shape[1], tonnetz.shape[1])
    mfccs    = mfccs[:, :min_frames]
    chroma   = chroma[:, :min_frames]
    mel      = mel[:, :min_frames]
    contrast = contrast[:, :min_frames]
    tonnetz  = tonnetz[:, :min_frames]

    concat = np.concatenate((mfccs, chroma, mel, contrast, tonnetz), axis=0).T
    return concat


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    # ── Validate arguments ───────────────────────────────────────────────────
    if len(sys.argv) < 2:
        print("Usage: python predict_single.py <path_to_audio.wav>")
        print("Example: python predict_single.py ../dataset/AUTISM/f1.wav")
        sys.exit(1)

    audio_path = sys.argv[1]
    if not os.path.exists(audio_path):
        print(f"[ERROR] File not found: '{audio_path}'")
        sys.exit(1)

    # ── Extract features ─────────────────────────────────────────────────────
    features = extract_features(audio_path)

    # ── Load trained model ───────────────────────────────────────────────────
    config_path  = vgg16BidirectionalLSTMAudioClassifier.get_config_file_path(MODEL_DIR)
    weights_path = vgg16BidirectionalLSTMAudioClassifier.get_weight_file_path(MODEL_DIR)

    if not os.path.exists(config_path) or not os.path.exists(weights_path):
        print("[ERROR] Trained model not found.")
        print(f"  Expected config : {config_path}")
        print(f"  Expected weights: {weights_path}")
        print("  Please run 'python train_net.py' first.")
        sys.exit(1)

    print("Loading model...")
    classifier = vgg16BidirectionalLSTMAudioClassifier()
    classifier.load_model(config_path, weights_path)

    # ── Predict ──────────────────────────────────────────────────────────────
    print("Running prediction...\n")
    pred_label, pred_probs = classifier.predict(features)

    # ── Map internal labels to display labels ────────────────────────────────
    display_map = {
        'AUTISM': 'autistic',
        'NORMAL': 'non_autistic'
    }

    display_pred = display_map.get(pred_label, pred_label).upper()

    # ── Display result ───────────────────────────────────────────────────────
    print("=" * 45)
    print("               RESULT")
    print("=" * 45)
    print(f" File          : {os.path.basename(audio_path)}")
    print(f" Predicted Class: {display_pred}")
    print()
    print(" Confidence Scores:")
    for idx, prob in enumerate(pred_probs):
        class_name = classifier.labels_idx2word[idx]
        display_name = display_map.get(class_name, class_name)
        # Match exact capitalization shown in the user's screenshot
        print(f"   {display_name}: {prob*100:6.2f}%")
    print("=" * 45)


if __name__ == '__main__':
    main()
