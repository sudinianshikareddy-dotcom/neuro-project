"""
Video Processing Module — Frame Extraction & Pose Estimation
Uses OpenCV for frame extraction and MediaPipe Tasks API for pose estimation.
Compatible with mediapipe >= 0.10.20 (Tasks API).
"""
import cv2
import os
import numpy as np
import urllib.request

from config import FRAME_INTERVAL_MS, MAX_FRAMES, SKELETON_CANVAS_SIZE, BASE_DIR

# ─── MediaPipe Tasks setup ───────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

# Model download URL and local path
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")

# Pose connections for drawing (33 landmarks)
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),  # face
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),  # left arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),  # right arm
    (11, 23), (12, 24), (23, 24),  # torso
    (23, 25), (25, 27), (27, 29), (27, 31),  # left leg
    (24, 26), (26, 28), (28, 30), (28, 32),  # right leg
]


def ensure_model_downloaded():
    """Download the pose landmarker model if not present."""
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading pose landmarker model to {MODEL_PATH}...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded successfully.")


def extract_frames(video_path, interval_ms=FRAME_INTERVAL_MS, max_frames=MAX_FRAMES):
    """
    Extract frames from a video at the given interval.
    Returns a list of BGR frames (numpy arrays).
    """
    frames = []
    vidcap = cv2.VideoCapture(video_path)
    if not vidcap.isOpened():
        print(f"[WARNING] Could not open video: {video_path}")
        return frames

    count = 0
    success = True
    while success and count < max_frames:
        vidcap.set(cv2.CAP_PROP_POS_MSEC, count * interval_ms)
        success, frame = vidcap.read()
        if success:
            frames.append(frame)
            count += 1

    vidcap.release()
    return frames


def estimate_poses(frames):
    """
    Run MediaPipe Pose Landmarker on a list of frames.
    Returns a list of pose landmark results (list of NormalizedLandmark lists, or None per frame).
    """
    ensure_model_downloaded()

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    landmarks_list = []
    with PoseLandmarker.create_from_options(options) as landmarker:
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            if result.pose_landmarks and len(result.pose_landmarks) > 0:
                landmarks_list.append(result.pose_landmarks[0])  # first person
            else:
                landmarks_list.append(None)

    return landmarks_list


def render_skeleton_on_frame(frame, landmarks):
    """
    Draw pose skeleton overlaid on the original frame.
    Returns the annotated frame.
    """
    annotated = frame.copy()
    if landmarks is None:
        return annotated

    h, w = annotated.shape[:2]

    # Draw connections
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            pt1 = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
            pt2 = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
            cv2.line(annotated, pt1, pt2, (0, 200, 255), 2)

    # Draw keypoints
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(annotated, (cx, cy), 4, (0, 255, 0), -1)

    return annotated


def render_skeleton_on_black(landmarks, canvas_size=SKELETON_CANVAS_SIZE):
    """
    Render pose skeleton on a black background.
    Returns the skeleton image.
    """
    canvas = np.zeros((canvas_size[1], canvas_size[0], 3), dtype=np.uint8)
    if landmarks is None:
        return canvas

    h, w = canvas_size[1], canvas_size[0]

    # Draw connections
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            pt1 = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
            pt2 = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
            cv2.line(canvas, pt1, pt2, (0, 200, 255), 2)

    # Draw keypoints
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(canvas, (cx, cy), 5, (0, 255, 0), -1)

    return canvas


def landmarks_to_array(landmarks):
    """
    Convert pose landmarks to a flat numpy array.
    Returns array of shape (33*3,) = (99,) for 33 keypoints × (x, y, z).
    """
    if landmarks is None:
        return np.zeros(33 * 3)
    coords = []
    for lm in landmarks:
        coords.extend([lm.x, lm.y, lm.z])
    # Pad if less than 33 landmarks
    while len(coords) < 99:
        coords.extend([0.0, 0.0, 0.0])
    return np.array(coords[:99])


def process_video(video_path):
    """
    Full video processing pipeline.
    Returns:
        frames: list of original BGR frames
        annotated_frames: list of frames with pose overlays
        skeleton_frames: list of skeletons on black background
        pose_features: numpy array of pose keypoints (num_frames, 99)
    """
    frames = extract_frames(video_path)
    if not frames:
        return [], [], [], np.array([])

    # Run pose estimation on all frames at once
    landmarks_list = estimate_poses(frames)

    annotated_frames = []
    skeleton_frames = []
    pose_features = []

    for frame, landmarks in zip(frames, landmarks_list):
        annotated = render_skeleton_on_frame(frame, landmarks)
        skeleton = render_skeleton_on_black(landmarks)
        features = landmarks_to_array(landmarks)

        annotated_frames.append(annotated)
        skeleton_frames.append(skeleton)
        pose_features.append(features)

    pose_features = np.array(pose_features)
    return frames, annotated_frames, skeleton_frames, pose_features


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = r"..\autism_data_anonymized\training_set\ASD\Subj_10_part_1.mp4"

    frames, annotated, skeletons, features = process_video(path)
    print(f"Extracted {len(frames)} frames")
    print(f"Pose features shape: {features.shape}")
