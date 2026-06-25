"""
train_net.py
Trains a Bidirectional LSTM audio classifier for ASD detection.

Dataset structure expected:
  ../dataset/
  ├── AUTISM/   (*.wav files)
  └── NORMAL/   (*.wav files)

Run:
  python train_net.py
"""

import os
import sys
import numpy as np
import librosa
from pathlib import Path
from sklearn.model_selection import train_test_split
from timeit import default_timer as timer
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt

# Suppress TensorFlow info/warnings for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from recurrent_networks_audio import vgg16BidirectionalLSTMAudioClassifier

# ─── Dataset Configuration ────────────────────────────────────────────────────
# Path to the audio dataset (relative to this script's location)
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset')
MODEL_DIR   = './models/autism_audio'

# Limit number of files per class for a quick training run.
# Set to None to use ALL available files.
MAX_SAMPLES_PER_CLASS = None  # Use ALL available files for better generalization

# ─── Feature Extraction ───────────────────────────────────────────────────────
def extract_features(filepath):
    """
    Extract multi-dimensional audio features from a .wav file.

    Returns a 2D numpy array of shape (num_frames, num_features) where
    num_features = 150 MFCCs + 12 chroma + 128 mel + 7 contrast + 6 tonnetz = 303.
    """
    sound, sr = librosa.load(filepath, sr=None)
    stft = np.abs(librosa.stft(sound))

    mfccs    = librosa.feature.mfcc(y=sound, sr=sr, n_mfcc=128)
    chroma   = librosa.feature.chroma_stft(S=stft, sr=sr)
    mel      = librosa.feature.melspectrogram(y=sound, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    tonnetz  = librosa.feature.tonnetz(y=librosa.effects.harmonic(sound), sr=sr)

    # Align all features to the shortest frame count to avoid shape mismatch
    min_frames = min(mfccs.shape[1], chroma.shape[1], mel.shape[1],
                     contrast.shape[1], tonnetz.shape[1])
    mfccs    = mfccs[:, :min_frames]
    chroma   = chroma[:, :min_frames]
    mel      = mel[:, :min_frames]
    contrast = contrast[:, :min_frames]
    tonnetz  = tonnetz[:, :min_frames]

    # Concatenate along feature axis -> shape (num_features, min_frames)
    # Transpose -> shape (min_frames, num_features)  [time-steps x features]
    concat = np.concatenate((mfccs, chroma, mel, contrast, tonnetz), axis=0).T
    return concat


# ─── Dataset Loading ──────────────────────────────────────────────────────────
def load_dataset(dataset_dir):
    """
    Walk the dataset directory.
    Each sub-folder name becomes the class label.

    Returns:
        file_paths : list of absolute .wav file paths
        labels     : corresponding list of string labels
    """
    if not os.path.exists(dataset_dir):
        print(f"\n[ERROR] Dataset directory not found: {dataset_dir}")
        print("Please ensure the 'dataset/' folder exists next to 'audio-main/'.")
        sys.exit(1)

    file_paths = []
    labels     = []

    class_folders = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])

    if not class_folders:
        print(f"[ERROR] No class sub-folders found inside: {dataset_dir}")
        sys.exit(1)

    print(f"\nFound classes: {class_folders}")

    for class_name in class_folders:
        class_path = os.path.join(dataset_dir, class_name)
        wav_files  = sorted([
            f for f in os.listdir(class_path)
            if f.lower().endswith('.wav')
        ])
        # Apply per-class limit if set
        if MAX_SAMPLES_PER_CLASS is not None:
            wav_files = wav_files[:MAX_SAMPLES_PER_CLASS]
        print(f"  {class_name}: using {len(wav_files)} .wav files")
        for wav in wav_files:
            file_paths.append(os.path.join(class_path, wav))
            labels.append(class_name)

    if not file_paths:
        print("[ERROR] No .wav files found in the dataset directory.")
        sys.exit(1)

    return file_paths, labels


# ─── Feature Cache ────────────────────────────────────────────────────────────
def data_points(file_paths, labels):
    """
    Extract or load cached features.
    Cache is invalidated automatically if the file count changes.
    """
    cache_x = Path('images_seq.npy')
    cache_y = Path('labels_seq.npy')

    # Validate cache: check that the saved label list matches current files
    if cache_x.exists() and cache_y.exists():
        cached_labels = np.load(cache_y, allow_pickle=True).tolist()
        if len(cached_labels) == len(labels):
            print("\nLoading cached features (delete images_seq.npy / labels_seq.npy to re-extract).")
            images = np.load(cache_x, allow_pickle=True)
            return np.array(cached_labels), images

    print(f"\nExtracting features from {len(file_paths)} files -- this may take a while...")
    images       = []
    valid_labels = []

    for i, (fp, lbl) in enumerate(zip(file_paths, labels)):
        print(f"  [{i+1}/{len(file_paths)}] {os.path.basename(fp)} ({lbl})", end='', flush=True)
        try:
            features = extract_features(fp)
            images.append(features)
            valid_labels.append(lbl)
            print(f"  -> shape {features.shape}")
        except Exception as e:
            # Skip corrupt or unreadable files gracefully
            print(f"  -> SKIPPED ({e})")

    if not images:
        print("[ERROR] Feature extraction failed for all files. Check audio files.")
        sys.exit(1)

    np.save(cache_x, np.array(images, dtype=object))
    np.save(cache_y, np.array(valid_labels, dtype=object))
    print(f"\nFeatures cached to images_seq.npy / labels_seq.npy")
    return np.array(valid_labels), np.array(images, dtype=object)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    start = timer()

    # 1. Load dataset file paths and labels from folder structure
    file_paths, labels = load_dataset(DATASET_DIR)

    # 2. Extract or load cached features
    labels_arr, images = data_points(file_paths, labels)

    print(f"\nTotal samples loaded: {len(labels_arr)}")
    print(f"Time to load/extract features: {timer() - start:.1f}s")

    # 3. Train/test split (80/20)
    x_train, x_test, y_train, y_test = train_test_split(
        list(images), list(labels_arr), test_size=0.2, random_state=42, stratify=labels_arr
    )
    print(f"Train size: {len(x_train)}, Test size: {len(x_test)}")

    # 4. Train the Bidirectional LSTM model
    classifier = vgg16BidirectionalLSTMAudioClassifier()
    history = classifier.fit(
        x_train, y_train,
        x_test=x_test,
        y_test=y_test,
        model_dir_path=MODEL_DIR
    )

    print(f"\nModel saved to: {MODEL_DIR}")

    # 5. Plot training history
    plt.figure(figsize=(10, 6))
    plt.title('Training History — Accuracy & Loss')
    acc_key = 'accuracy' if 'accuracy' in history.history else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history.history else 'val_acc'
    plt.plot(history.history[acc_key],     label='Train Accuracy')
    plt.plot(history.history[val_acc_key], label='Val Accuracy')
    plt.plot(history.history['loss'],      label='Train Loss')
    plt.plot(history.history['val_loss'],  label='Val Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.tight_layout()
    plt.savefig('history.png')
    plt.close()
    print("Training plot saved to history.png")
    print(f"Total time: {timer() - start:.1f}s")


if __name__ == '__main__':
    main()
