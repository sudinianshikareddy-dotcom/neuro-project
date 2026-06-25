"""
prediction.py
Runs batch inference on the entire test set and prints a classification report.

It walks the 'dataset/' folder (all class sub-folders) and uses the trained model
to predict each file, then compares against ground-truth folder-based labels.

Run:
  python prediction.py
"""

import os
import sys
import numpy as np
import librosa
import pandas as pd
from timeit import default_timer as timer
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from recurrent_networks_audio import vgg16BidirectionalLSTMAudioClassifier

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset')
MODEL_DIR   = './models/autism_audio'


# ─── Feature Extraction ───────────────────────────────────────────────────────
def extract_features(filepath):
    """Extract audio features (MFCCs + chroma + mel + contrast + tonnetz)."""
    sound, sr = librosa.load(filepath, sr=None)
    stft = np.abs(librosa.stft(sound))

    mfccs    = librosa.feature.mfcc(y=sound, sr=sr, n_mfcc=150)
    chroma   = librosa.feature.chroma_stft(S=stft, sr=sr)
    mel      = librosa.feature.melspectrogram(y=sound, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    tonnetz  = librosa.feature.tonnetz(y=librosa.effects.harmonic(sound), sr=sr)

    min_frames = min(mfccs.shape[1], chroma.shape[1], mel.shape[1],
                     contrast.shape[1], tonnetz.shape[1])
    concat = np.concatenate(
        (mfccs[:, :min_frames], chroma[:, :min_frames], mel[:, :min_frames],
         contrast[:, :min_frames], tonnetz[:, :min_frames]), axis=0
    ).T
    return concat


# ─── Dataset Loading ──────────────────────────────────────────────────────────
def load_dataset(dataset_dir):
    """Return (file_paths, labels) by walking class sub-folders."""
    if not os.path.exists(dataset_dir):
        print(f"[ERROR] Dataset directory not found: {dataset_dir}")
        sys.exit(1)

    file_paths, labels = [], []
    for cls in sorted(os.listdir(dataset_dir)):
        cls_path = os.path.join(dataset_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        for fname in sorted(os.listdir(cls_path)):
            if fname.lower().endswith('.wav'):
                file_paths.append(os.path.join(cls_path, fname))
                labels.append(cls)

    print(f"Total files: {len(file_paths)}")
    return file_paths, labels


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    start = timer()

    # ── Load dataset ─────────────────────────────────────────────────────────
    file_paths, true_labels = load_dataset(DATASET_DIR)

    # ── Load model ───────────────────────────────────────────────────────────
    config_path  = vgg16BidirectionalLSTMAudioClassifier.get_config_file_path(MODEL_DIR)
    weights_path = vgg16BidirectionalLSTMAudioClassifier.get_weight_file_path(MODEL_DIR)

    if not os.path.exists(config_path):
        print("[ERROR] Model not found. Please run 'python train_net.py' first.")
        sys.exit(1)

    classifier = vgg16BidirectionalLSTMAudioClassifier()
    classifier.load_model(config_path, weights_path)
    label_map = classifier.labels           # name → idx
    idx2label = classifier.labels_idx2word  # idx  → name

    print(f"Time to load model: {timer() - start:.1f}s")
    print("Running predictions on all files...\n")

    # ── Predict ───────────────────────────────────────────────────────────────
    pred_labels  = []
    pred_probs   = []
    valid_truth  = []
    valid_names  = []

    for fp, lbl in zip(file_paths, true_labels):
        fname = os.path.basename(fp)
        try:
            features = extract_features(fp)
            pred_label, probs = classifier.predict(features)
            pred_labels.append(pred_label)
            pred_probs.append(probs)
            valid_truth.append(lbl)
            valid_names.append(fname)
            print(f"  {fname:30s}  truth={lbl:<10s}  pred={pred_label}")
        except Exception as e:
            print(f"  {fname}: SKIPPED — {e}")

    # ── Save CSVs ─────────────────────────────────────────────────────────────
    preds_arr   = np.array(pred_probs)
    classes     = [idx2label[i] for i in range(len(label_map))]
    truth_int   = [label_map.get(l, 0) for l in valid_truth]
    pred_int    = [label_map.get(l, 0) for l in pred_labels]

    np.savetxt('pred.csv',        preds_arr,            delimiter=',')
    np.savetxt('class_preds.csv', np.array(pred_int),   delimiter=',')
    np.savetxt('truth.csv',       np.array(truth_int),  delimiter=',')

    # Also save a readable predictions table
    df = pd.DataFrame({
        'filename'    : valid_names,
        'true_label'  : valid_truth,
        'pred_label'  : pred_labels,
        'correct'     : [t == p for t, p in zip(valid_truth, pred_labels)],
    })
    for i, cls in enumerate(classes):
        df[f'prob_{cls}'] = preds_arr[:, i]
    df.to_csv('predictions.csv', index=False)
    print("\nResults saved to predictions.csv")

    # ── Classification report ────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(truth_int, pred_int, target_names=classes, zero_division=0))

    # ── Confusion matrix ─────────────────────────────────────────────────────
    cm = confusion_matrix(truth_int, pred_int)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("Confusion matrix saved to confusion_matrix.png")
    print(f"\nTotal time: {timer() - start:.1f}s")


if __name__ == '__main__':
    main()
