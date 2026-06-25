"""
End-to-End Pipeline Orchestrator
Ties together video processing, audio processing, feature extraction, fusion, and classification.
"""
import os
import sys
import numpy as np
import gc

from config import (
    TRAIN_DIR, ASD_LABEL, TD_LABEL, LABEL_MAP, LABEL_NAMES,
    MAX_VIDEOS_PER_CLASS, CLASSIFIER_TYPE,
)
from video_processor import process_video, extract_frames
from video_feature_extractor import build_vgg16_extractor, extract_frame_features, get_video_feature_vector
from audio_processor import extract_audio_features
from feature_fusion import fuse_features
from classifier import train_classifier, save_model, load_model, predict


def run_pipeline(video_path, model=None, scaler=None, extractor=None):
    """
    Run the full multimodal pipeline on a single video.

    Returns a dict with all intermediate and final results:
        - frames, annotated_frames, skeleton_frames, pose_features
        - video_feature_vector
        - audio_feature_vector, raw_audio, sr, mfcc, chroma, mel_spec, spectral_contrast
        - fused_features
        - prediction_label, prediction_prob, proba_array
    """
    results = {}

    # ── Step 1: Video Processing ──
    print("[1/5] Processing video frames & pose estimation...")
    frames, annotated_frames, skeleton_frames, pose_features = process_video(video_path)
    results["frames"] = frames
    results["annotated_frames"] = annotated_frames
    results["skeleton_frames"] = skeleton_frames
    results["pose_features"] = pose_features

    # ── Step 2: VGG16 Feature Extraction ──
    print("[2/5] Extracting VGG16 visual features...")
    if extractor is None:
        extractor = build_vgg16_extractor()
    frame_features = extract_frame_features(extractor, frames)
    video_vec = get_video_feature_vector(frame_features)
    results["frame_features"] = frame_features
    results["video_feature_vector"] = video_vec

    # ── Step 3: Audio Processing ──
    print("[3/5] Extracting audio features...")
    audio_vec, raw_audio, sr, mfcc, chroma, mel_spec, sc = extract_audio_features(video_path)
    results["audio_feature_vector"] = audio_vec
    results["raw_audio"] = raw_audio
    results["sr"] = sr
    results["mfcc"] = mfcc
    results["chroma"] = chroma
    results["mel_spec"] = mel_spec
    results["spectral_contrast"] = sc

    # ── Step 4: Feature Fusion ──
    print("[4/5] Fusing multimodal features...")
    fused = fuse_features(video_vec, audio_vec, pose_features)
    results["fused_features"] = fused

    # ── Step 5: Prediction ──
    print("[5/5] Making prediction...")
    if model is not None and scaler is not None:
        label, prob, proba = predict(model, scaler, fused)
        results["prediction_label"] = label
        results["prediction_prob"] = prob
        results["proba_array"] = proba
        results["prediction_text"] = LABEL_NAMES.get(label, "Unknown")
    else:
        results["prediction_label"] = None
        results["prediction_prob"] = None
        results["proba_array"] = None
        results["prediction_text"] = "No trained model available"

    print("Pipeline complete!")
    return results


def collect_dataset_features(data_dir=TRAIN_DIR, max_per_class=MAX_VIDEOS_PER_CLASS):
    """
    Process all videos in the dataset and collect feature vectors + labels.
    Returns X (features), y (labels).
    """
    extractor = build_vgg16_extractor()
    X = []
    y = []

    for label_str in [ASD_LABEL, TD_LABEL]:
        class_dir = os.path.join(data_dir, label_str)
        if not os.path.isdir(class_dir):
            print(f"[WARNING] Directory not found: {class_dir}")
            continue

        videos = sorted([f for f in os.listdir(class_dir) if f.endswith(".mp4")])
        if max_per_class is not None:
            videos = videos[:max_per_class]

        print(f"\nProcessing {len(videos)} videos from class '{label_str}'...")

        for i, video_file in enumerate(videos):
            video_path = os.path.join(class_dir, video_file)
            try:
                # Extract video frames and features
                frames = extract_frames(video_path)
                frame_features = extract_frame_features(extractor, frames)
                video_vec = get_video_feature_vector(frame_features)

                # Extract audio features
                audio_vec, _, _, _, _, _, _ = extract_audio_features(video_path)

                # Extract pose features
                _, _, _, pose_features = process_video(video_path)

                # Fuse all features
                fused = fuse_features(video_vec, audio_vec, pose_features)

                X.append(fused)
                y.append(LABEL_MAP[label_str])

                if (i + 1) % 20 == 0:
                    print(f"  Processed {i + 1}/{len(videos)} videos")

            except Exception as e:
                print(f"  [ERROR] Failed on {video_file}: {e}")

            gc.collect()

    X = np.array(X)
    y = np.array(y)
    print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y


def train_model(data_dir=TRAIN_DIR, model_type=CLASSIFIER_TYPE, max_per_class=MAX_VIDEOS_PER_CLASS):
    """
    Full training pipeline: collect features from dataset → train classifier → save model.
    """
    print("=" * 60)
    print("ASD Multimodal Detection — Training Pipeline")
    print("=" * 60)

    X, y = collect_dataset_features(data_dir, max_per_class)

    if len(X) == 0:
        print("[ERROR] No features collected. Check dataset path.")
        return

    model, scaler, report = train_classifier(X, y, model_type)
    save_model(model, scaler, model_type)

    return model, scaler, report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ASD Multimodal Pipeline")
    parser.add_argument("--train", action="store_true", help="Train the classifier on the dataset")
    parser.add_argument("--predict", type=str, help="Path to a video for prediction")
    parser.add_argument("--model", type=str, default=CLASSIFIER_TYPE, help="Classifier type: svm, rf, nn")
    parser.add_argument("--max-videos", type=int, default=MAX_VIDEOS_PER_CLASS, help="Max videos per class")
    args = parser.parse_args()

    if args.train:
        train_model(model_type=args.model, max_per_class=args.max_videos)
    elif args.predict:
        model, scaler = load_model(args.model)
        results = run_pipeline(args.predict, model=model, scaler=scaler)
        print(f"\nResult: {results['prediction_text']}")
        if results['proba_array'] is not None:
            print(f"Probability: Non-Autism={results['proba_array'][0]:.3f}, Autism={results['proba_array'][1]:.3f}")
    else:
        parser.print_help()
