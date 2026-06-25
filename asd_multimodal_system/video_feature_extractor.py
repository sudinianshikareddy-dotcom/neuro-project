"""
VGG16 Video Feature Extractor
Extracts deep visual features from video frames using a pretrained VGG16 model (PyTorch).
"""
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import gc

from config import DEVICE, VGG16_FEATURE_DIM, IMAGE_MEAN, IMAGE_STD, FRAME_SIZE


# Preprocessing transform for VGG16
vgg16_transform = transforms.Compose([
    transforms.Resize(FRAME_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
])


def build_vgg16_extractor():
    """
    Build a VGG16 feature extractor (removes the classifier head).
    Returns a model that outputs 512-dimensional feature vectors.
    """
    vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    # Use features + adaptive avg pool → output: (batch, 512, 7, 7) → pool → (batch, 512)
    extractor = nn.Sequential(
        vgg16.features,
        vgg16.avgpool,
        nn.Flatten(),
        # Take only the first Linear layer input (25088) → reduce to 512 via avg
    )
    # Actually, let's use a simpler approach: features + global average pooling
    extractor = nn.Sequential(
        vgg16.features,          # (batch, 512, 7, 7)
        nn.AdaptiveAvgPool2d(1), # (batch, 512, 1, 1)
        nn.Flatten(),            # (batch, 512)
    )
    extractor = extractor.to(DEVICE)
    extractor.eval()
    return extractor


def preprocess_frame(frame):
    """
    Preprocess a BGR OpenCV frame for VGG16.
    Returns a tensor of shape (1, 3, 224, 224).
    """
    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    tensor = vgg16_transform(pil_image).unsqueeze(0)
    return tensor.to(DEVICE)


def extract_frame_features(extractor, frames):
    """
    Extract VGG16 features for a list of frames.
    Returns numpy array of shape (num_frames, 512).
    """
    if not frames:
        return np.zeros((0, VGG16_FEATURE_DIM))

    features = []
    with torch.no_grad():
        for frame in frames:
            tensor = preprocess_frame(frame)
            feat = extractor(tensor).cpu().numpy().ravel()
            features.append(feat)
            gc.collect()

    return np.array(features)


def get_video_feature_vector(frame_features):
    """
    Aggregate per-frame features into a single video feature vector.
    Uses mean pooling across frames.
    Returns a 1D numpy array of shape (512,).
    """
    if frame_features is None or len(frame_features) == 0:
        return np.zeros(VGG16_FEATURE_DIM)
    return np.mean(frame_features, axis=0)


if __name__ == "__main__":
    import sys
    from video_processor import extract_frames

    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = r"..\autism_data_anonymized\training_set\ASD\Subj_10_part_1.mp4"

    print("Building VGG16 extractor...")
    extractor = build_vgg16_extractor()

    print("Extracting frames...")
    frames = extract_frames(path)
    print(f"Got {len(frames)} frames")

    print("Extracting features...")
    frame_features = extract_frame_features(extractor, frames)
    print(f"Per-frame features shape: {frame_features.shape}")

    video_vec = get_video_feature_vector(frame_features)
    print(f"Video feature vector shape: {video_vec.shape}")
