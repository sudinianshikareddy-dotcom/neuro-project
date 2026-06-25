"""
Central Configuration for ASD Multimodal Detection System
"""
import os
import torch

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# Dataset paths
DATASET_DIR = os.path.join(PROJECT_ROOT, "autism_data_anonymized")
TRAIN_DIR = os.path.join(DATASET_DIR, "training_set")
TEST_DIR = os.path.join(DATASET_DIR, "testing_set")
ASD_LABEL = "ASD"
TD_LABEL = "TD"

# Model save directory
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Temporary files
TEMP_DIR = os.path.join(BASE_DIR, "temp")
os.makedirs(TEMP_DIR, exist_ok=True)

# ─── DEVICE ──────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── VIDEO PROCESSING ────────────────────────────────────────────────────────
FRAME_INTERVAL_MS = 1000          # Extract 1 frame per second
MAX_FRAMES = 15                   # Maximum frames per video
FRAME_SIZE = (224, 224)           # VGG16 input size
SKELETON_CANVAS_SIZE = (480, 480) # Pose skeleton rendering size

# ─── VGG16 FEATURE EXTRACTION ────────────────────────────────────────────────
VGG16_FEATURE_DIM = 512           # Output dimension from VGG16 features layer
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

# ─── AUDIO PROCESSING ────────────────────────────────────────────────────────
AUDIO_SR = 22050                  # Sample rate for audio processing
N_MFCC = 13                      # Number of MFCC coefficients
N_CHROMA = 12                    # Number of chroma bins
N_MELS = 128                     # Number of mel bands for spectrogram
HOP_LENGTH = 512                  # Hop length for audio features

# ─── CLASSIFIER ──────────────────────────────────────────────────────────────
CLASSIFIER_TYPE = "rf"            # Options: "svm", "rf", "nn"
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 20
SVM_KERNEL = "rbf"
SVM_C = 10.0
NN_HIDDEN_LAYERS = [256, 128, 64]
NN_EPOCHS = 50
NN_BATCH_SIZE = 32
NN_LEARNING_RATE = 1e-3

# ─── TRAINING ────────────────────────────────────────────────────────────────
MAX_VIDEOS_PER_CLASS = 100        # Limit for faster training (set None for all)
TEST_SPLIT = 0.2
RANDOM_SEED = 42

# ─── LABELS ──────────────────────────────────────────────────────────────────
LABEL_MAP = {ASD_LABEL: 1, TD_LABEL: 0}
LABEL_NAMES = {1: "Autism Detected", 0: "Non-Autism"}
CLASS_NAMES = ["Non-Autism (TD)", "Autism (ASD)"]
