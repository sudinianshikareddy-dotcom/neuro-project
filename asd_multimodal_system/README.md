# 🧠 ASD Multimodal Detection System

Multimodal AI system for Autism Spectrum Disorder (ASD) detection using both **video** and **audio** features from behavioral assessment videos (ADOS-like interaction sessions).

The system analyzes a person's facial expressions, gestures, body movements, and speech patterns from a video and predicts whether the person may show signs of **Autism** or **Non-Autism**.

---

## 📁 Project Structure

```
asd_multimodal_system/
├── app.py                      # Streamlit interactive interface
├── config.py                   # Central configuration
├── video_processor.py          # Frame extraction + pose estimation (OpenCV + MediaPipe)
├── audio_processor.py          # Audio extraction + MFCC/Chroma/Spectrogram (Librosa)
├── video_feature_extractor.py  # VGG16 deep feature extraction (PyTorch)
├── feature_fusion.py           # Multimodal feature fusion (concatenation)
├── classifier.py               # ML classifiers: SVM, Random Forest, Neural Network
├── pipeline.py                 # End-to-end pipeline orchestrator
├── generate_diagram.py         # Architecture diagram generator
├── requirements.txt            # Dependencies
├── README.md                   # This file
└── models/                     # Saved trained models
```

---

## 🔧 Installation

### Prerequisites
- Python 3.9+
- pip

### Setup

```bash
cd asd_multimodal_system
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Train a Model

Train a classifier on the dataset:

```bash
# Random Forest (default, recommended)
python pipeline.py --train --model rf --max-videos 100

# SVM
python pipeline.py --train --model svm --max-videos 100

# Neural Network
python pipeline.py --train --model nn --max-videos 100
```

> **Note:** `--max-videos` controls how many videos per class to process. Set to a smaller number for faster training. Remove the flag to use all videos.

### 2. Run Prediction on a Single Video

```bash
python pipeline.py --predict path/to/video.mp4 --model rf
```

### 3. Launch the Interactive Streamlit App

```bash
streamlit run app.py
```

This opens an interactive interface in your browser at `http://localhost:8501` where you can:
- Upload a video or select one from the dataset
- View extracted frames with pose estimation overlays
- Visualize audio features (MFCC, Chroma, Spectrogram, Spectral Contrast)
- See the fused feature vector
- Get the final Autism/Non-Autism prediction with probability

### 4. Generate Architecture Diagram

```bash
python generate_diagram.py
```

This saves `architecture_diagram.png` in the project folder.

---

## 🏗 Pipeline Architecture

```
User Input Video (MP4)
        ↓
   ┌────┴────┐
   ↓         ↓
Frame       Audio
Extraction  Extraction
   ↓         ↓
Pose        MFCC + Chroma +
Estimation  Spectrogram +
   ↓        Spectral Contrast
VGG16       ↓
Features    Audio Features
   ↓         ↓
   └────┬────┘
        ↓
   Feature Fusion
   (Concatenation)
        ↓
   ML Classifier
   (SVM / RF / NN)
        ↓
   Prediction
   (Autism / Non-Autism)
```

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Video Processing | OpenCV |
| Pose Estimation | MediaPipe |
| Visual Features | VGG16 (PyTorch) |
| Audio Processing | Librosa, MoviePy |
| ML Classification | Scikit-learn |
| Interactive UI | Streamlit |
| Diagram Generation | Matplotlib |

---

## 📊 Dataset

Expected structure:
```
autism_data_anonymized/
├── training_set/
│   ├── ASD/          # Autism videos
│   │   ├── Subj_10_part_1.mp4
│   │   └── ...
│   └── TD/           # Non-Autism (Typically Developing) videos
│       ├── Subj_1_part_1.mp4
│       └── ...
└── testing_set/
    ├── ASD/
    └── TD/
```

---

## ⚠️ Disclaimer

This is a **research prototype** for academic and demonstration purposes only. It is **NOT** a clinical diagnostic tool. ASD diagnosis should only be made by qualified healthcare professionals using established clinical methods.
