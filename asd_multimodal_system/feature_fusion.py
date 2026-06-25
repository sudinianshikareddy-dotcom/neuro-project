"""
Feature Fusion Module
Combines video and audio feature vectors into a unified multimodal representation.
"""
import numpy as np
from config import VGG16_FEATURE_DIM, N_MFCC, N_CHROMA


def fuse_features(video_features, audio_features, pose_features=None):
    """
    Fuse video (VGG16), audio, and optionally pose features via concatenation.

    Args:
        video_features: 1D array from VGG16 (512,)
        audio_features: 1D array from audio processor (64,)
        pose_features: 1D array from pose estimation (99,) or None

    Returns:
        fused: 1D concatenated feature vector
    """
    parts = []

    if video_features is not None and len(video_features) > 0:
        parts.append(video_features.ravel())

    if audio_features is not None and len(audio_features) > 0:
        parts.append(audio_features.ravel())

    if pose_features is not None and len(pose_features) > 0:
        # Aggregate pose features across frames (mean)
        if pose_features.ndim == 2:
            pose_agg = np.mean(pose_features, axis=0)
        else:
            pose_agg = pose_features.ravel()
        parts.append(pose_agg)

    if not parts:
        return np.zeros(VGG16_FEATURE_DIM)

    fused = np.concatenate(parts)
    return fused


def get_feature_dimensions():
    """
    Return a dict describing the dimensions of each feature component.
    """
    audio_dim = N_MFCC * 2 + N_CHROMA * 2 + 7 * 2  # mean + std for each
    return {
        "VGG16 Video Features": VGG16_FEATURE_DIM,
        "Audio Features (MFCC+Chroma+SC)": audio_dim,
        "Pose Keypoints": 99,  # 33 landmarks × 3 coords
        "Total Fused": VGG16_FEATURE_DIM + audio_dim + 99,
    }


if __name__ == "__main__":
    # Quick test
    video_feat = np.random.randn(512)
    audio_feat = np.random.randn(64)
    pose_feat = np.random.randn(5, 99)  # 5 frames, 99 keypoint values

    fused = fuse_features(video_feat, audio_feat, pose_feat)
    print(f"Fused vector shape: {fused.shape}")
    print(f"Feature dimensions: {get_feature_dimensions()}")
