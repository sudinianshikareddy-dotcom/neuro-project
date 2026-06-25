"""
ASD Multimodal Detection System — Streamlit Interactive Interface
Provides an interactive architecture visualization and working prototype.
"""
import os
import sys
import tempfile
import numpy as np
import cv2
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    CLASSIFIER_TYPE, LABEL_NAMES, CLASS_NAMES,
    BASE_DIR, VGG16_FEATURE_DIM, N_MFCC, N_CHROMA,
)


# ─── PAGE CONFIG ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ASD Multimodal Detection System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f2027 100%);
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(74, 158, 255, 0.2);
    }

    .main-header h1 {
        color: #4a9eff;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .main-header p {
        color: #8ab4f8;
        font-size: 1.1rem;
        font-weight: 300;
    }

    .stage-header {
        background: linear-gradient(90deg, rgba(74, 158, 255, 0.15), transparent);
        padding: 0.8rem 1.2rem;
        border-left: 4px solid #4a9eff;
        border-radius: 0 8px 8px 0;
        margin: 1.5rem 0 1rem 0;
    }

    .stage-header h2 {
        color: #4a9eff;
        margin: 0;
        font-size: 1.3rem;
    }

    .prediction-card {
        text-align: center;
        padding: 2rem;
        border-radius: 16px;
        margin: 1rem 0;
    }

    .prediction-autism {
        background: linear-gradient(135deg, #a93226 0%, #7b241c 100%);
        border: 2px solid #e74c3c;
    }

    .prediction-nonautism {
        background: linear-gradient(135deg, #1a472a 0%, #145a32 100%);
        border: 2px solid #27ae60;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        border: 1px solid rgba(74, 158, 255, 0.2);
    }

    .metric-card h3 {
        color: #8ab4f8;
        font-size: 0.9rem;
        font-weight: 400;
        margin-bottom: 0.3rem;
    }

    .metric-card .value {
        color: #4a9eff;
        font-size: 1.8rem;
        font-weight: 700;
    }

    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4a9eff, #00d4aa);
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f23 0%, #1a1a2e 100%);
    }

    .feature-bar {
        background: #1a1a2e;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid rgba(74, 158, 255, 0.15);
    }
</style>
""", unsafe_allow_html=True)


# ─── CACHED LOADERS ───────────────────────────────────────────────────────

@st.cache_resource
def load_vgg16():
    """Load VGG16 feature extractor (cached)."""
    from video_feature_extractor import build_vgg16_extractor
    return build_vgg16_extractor()


@st.cache_resource
def load_classifier(model_type=CLASSIFIER_TYPE):
    """Load trained classifier (cached)."""
    from classifier import load_model
    return load_model(model_type)


# ─── SIDEBAR ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    classifier_type = st.selectbox(
        "Classifier Model",
        ["rf", "svm", "nn"],
        format_func=lambda x: {"rf": "🌲 Random Forest", "svm": "📐 SVM", "nn": "🧠 Neural Network"}[x],
        index=0,
    )

    st.markdown("---")
    st.markdown("## 📊 Pipeline Stages")
    st.markdown("""
    1. 📹 **Video Upload**
    2. 🎞 **Frame Extraction & Pose**
    3. 🔊 **Audio Features**
    4. 🔗 **Feature Fusion**
    5. 🎯 **Prediction**
    """)

    st.markdown("---")
    st.markdown("## 🏗 Architecture")
    if st.button("📐 Generate Architecture Diagram"):
        from generate_diagram import generate_architecture_diagram
        diagram_path = generate_architecture_diagram()
        st.success("Diagram generated!")
        st.image(diagram_path, caption="System Architecture")


# ─── MAIN HEADER ──────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🧠 ASD Multimodal Detection System</h1>
    <p>Autism Spectrum Disorder Screening using Video & Audio Behavioral Analysis</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1: VIDEO UPLOAD
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="stage-header">
    <h2>📹 Stage 1 — Upload Video</h2>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    uploaded_file = st.file_uploader(
        "Upload a behavioral assessment video (MP4)",
        type=["mp4", "avi", "mov"],
        help="Upload a video from a social interaction session for analysis",
    )

with col2:
    use_sample = st.checkbox("Use sample from dataset", value=False)
    if use_sample:
        sample_class = st.selectbox("Class", ["ASD", "TD"])
        sample_id = st.text_input("Video name", value="Subj_10_part_1.mp4")

# Determine video path
video_path = None
if uploaded_file is not None:
    # Save uploaded file to temp
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    tfile.flush()
    video_path = tfile.name
    tfile.close()  # Close handle so OpenCV can read on Windows
    st.video(video_path)
elif use_sample:
    from config import TRAIN_DIR
    sample_path = os.path.join(TRAIN_DIR, sample_class, sample_id)
    if os.path.exists(sample_path):
        video_path = sample_path
        st.success(f"Loaded sample: `{sample_id}` from `{sample_class}/`")
    else:
        st.error(f"Sample not found: `{sample_path}`")


# ═══════════════════════════════════════════════════════════════════════════
# RUN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

if video_path and st.button("🚀 Run Full Analysis Pipeline", type="primary", use_container_width=True):

    progress = st.progress(0, text="Initializing pipeline...")

    # ── Step 1: Video Processing ──
    progress.progress(5, text="🎞 Extracting frames & estimating pose...")
    from video_processor import process_video
    frames, annotated_frames, skeleton_frames, pose_features = process_video(video_path)

    # ── Step 2: VGG16 Features ──
    progress.progress(30, text="🧠 Extracting VGG16 visual features...")
    from video_feature_extractor import extract_frame_features, get_video_feature_vector
    extractor = load_vgg16()
    frame_features = extract_frame_features(extractor, frames)
    video_vec = get_video_feature_vector(frame_features)

    # ── Step 3: Audio Features ──
    progress.progress(55, text="🔊 Extracting audio features...")
    from audio_processor import extract_audio_features
    audio_vec, raw_audio, sr, mfcc, chroma, mel_spec, spectral_contrast = extract_audio_features(video_path)

    # ── Step 4: Fusion ──
    progress.progress(75, text="🔗 Fusing multimodal features...")
    from feature_fusion import fuse_features
    fused = fuse_features(video_vec, audio_vec, pose_features)

    # ── Step 5: Prediction ──
    progress.progress(90, text="🎯 Making prediction...")
    from classifier import predict as clf_predict
    model, scaler = load_classifier(classifier_type)

    pred_label = pred_prob = proba_array = _used_model = None

    # ── Method A: Trained multimodal sklearn classifier (best if available) ──
    if model is not None and scaler is not None:
        pred_label  = None
        pred_prob   = None
        proba_array = None
        try:
            pred_label, pred_prob, proba_array = clf_predict(model, scaler, fused)
            _used_model = f"{classifier_type.upper()} Multimodal Classifier"
        except Exception as _e:
            st.warning(f"Multimodal classifier failed: {_e}")

    # ── Method B: Pose-based predictor (works on raw + OpenPose video) ──
    if pred_label is None:
        try:
            _pose_backend = os.path.abspath(
                os.path.join(BASE_DIR, '..', 'webapp', 'backend')
            )
            if _pose_backend not in sys.path:
                sys.path.insert(0, _pose_backend)
            from pose_predictor import predict_pose as _pose_predict
            _pose_result  = _pose_predict(video_path)
            _pose_label   = 1 if _pose_result['prediction'] == 'Autism Detected' else 0
            _pose_prob    = _pose_result['confidence'] / 100.0
            _pose_proba   = np.array([1.0 - _pose_prob if _pose_label == 1 else _pose_prob,
                                      _pose_prob       if _pose_label == 1 else 1.0 - _pose_prob])
            pred_label    = _pose_label
            pred_prob     = _pose_prob
            proba_array   = _pose_proba
            _used_model   = "Pose Predictor (MediaPipe keypoints – works on raw + OpenPose video)"
        except Exception as _pe:
            st.warning(f"Pose predictor failed: {_pe}")

    # ── Method C: VGG16+LSTM fallback (raw video only) ──
    if pred_label is None:
        try:
            _vgg_backend = os.path.abspath(
                os.path.join(BASE_DIR, '..', 'webapp', 'backend')
            )
            if _vgg_backend not in sys.path:
                sys.path.insert(0, _vgg_backend)
            from video_model import predict_video as _vgg_predict
            _vgg_result  = _vgg_predict(video_path)
            pred_label   = 1 if _vgg_result['prediction'] == 'Autism Detected' else 0
            pred_prob    = _vgg_result['confidence'] / 100.0
            proba_array  = np.array([1.0 - pred_prob, pred_prob])
            _used_model  = "VGG16+LSTM (raw video only – less accurate for OpenPose video)"
        except Exception as _ve:
            st.error(f"⚠️ All prediction methods failed: {_ve}")

    progress.progress(100, text="✅ Analysis complete!")

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 2: VIDEO PROCESSING VISUALIZATION
    # ═══════════════════════════════════════════════════════════════════════

    st.markdown("""
    <div class="stage-header">
        <h2>🎞 Stage 2 — Video Processing Visualization</h2>
    </div>
    """, unsafe_allow_html=True)

    # Metrics
    mcol1, mcol2, mcol3 = st.columns(3)
    with mcol1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Frames Extracted</h3>
            <div class="value">{len(frames)}</div>
        </div>
        """, unsafe_allow_html=True)
    with mcol2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Pose Keypoints</h3>
            <div class="value">{pose_features.shape[1] if len(pose_features) > 0 else 0}</div>
        </div>
        """, unsafe_allow_html=True)
    with mcol3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>VGG16 Feature Dim</h3>
            <div class="value">{VGG16_FEATURE_DIM}</div>
        </div>
        """, unsafe_allow_html=True)

    # Frame visualization
    if frames:
        st.markdown("#### 📸 Extracted Frames")
        frame_tabs = st.tabs(["Original Frames", "Pose Estimation", "Skeleton (Black BG)"])

        with frame_tabs[0]:
            cols = st.columns(min(len(frames), 5))
            for i, frame in enumerate(frames[:5]):
                with cols[i]:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    st.image(rgb, caption=f"Frame {i+1}", use_container_width=True)

        with frame_tabs[1]:
            cols = st.columns(min(len(annotated_frames), 5))
            for i, frame in enumerate(annotated_frames[:5]):
                with cols[i]:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    st.image(rgb, caption=f"Pose {i+1}", use_container_width=True)

        with frame_tabs[2]:
            cols = st.columns(min(len(skeleton_frames), 5))
            for i, frame in enumerate(skeleton_frames[:5]):
                with cols[i]:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    st.image(rgb, caption=f"Skeleton {i+1}", use_container_width=True)

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 3: AUDIO FEATURE VISUALIZATION
    # ═══════════════════════════════════════════════════════════════════════

    st.markdown("""
    <div class="stage-header">
        <h2>🔊 Stage 3 — Audio Feature Visualization</h2>
    </div>
    """, unsafe_allow_html=True)

    from audio_processor import (
        plot_waveform, plot_mfcc, plot_chroma,
        plot_mel_spectrogram, plot_spectral_contrast,
    )

    if raw_audio is not None and len(raw_audio) > 0:
        # Waveform
        st.markdown("#### 📈 Audio Waveform")
        fig_wave = plot_waveform(raw_audio, sr)
        st.pyplot(fig_wave)
        plt.close(fig_wave)

        # Feature plots in tabs
        audio_tabs = st.tabs(["MFCC", "Chroma", "Mel-Spectrogram", "Spectral Contrast"])

        with audio_tabs[0]:
            if mfcc is not None:
                fig_mfcc = plot_mfcc(mfcc, sr)
                st.pyplot(fig_mfcc)
                plt.close(fig_mfcc)

        with audio_tabs[1]:
            if chroma is not None:
                fig_chroma = plot_chroma(chroma, sr)
                st.pyplot(fig_chroma)
                plt.close(fig_chroma)

        with audio_tabs[2]:
            if mel_spec is not None:
                fig_mel = plot_mel_spectrogram(mel_spec, sr)
                st.pyplot(fig_mel)
                plt.close(fig_mel)

        with audio_tabs[3]:
            if spectral_contrast is not None:
                fig_sc = plot_spectral_contrast(spectral_contrast, sr)
                st.pyplot(fig_sc)
                plt.close(fig_sc)
    else:
        st.warning("⚠️ No audio detected in this video clip. Audio features are zero-padded.")

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 4: FEATURE FUSION
    # ═══════════════════════════════════════════════════════════════════════

    st.markdown("""
    <div class="stage-header">
        <h2>🔗 Stage 4 — Feature Fusion</h2>
    </div>
    """, unsafe_allow_html=True)

    from feature_fusion import get_feature_dimensions
    dims = get_feature_dimensions()

    fcol1, fcol2, fcol3, fcol4 = st.columns(4)
    for col, (name, dim) in zip([fcol1, fcol2, fcol3, fcol4], dims.items()):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{name}</h3>
                <div class="value">{dim}</div>
            </div>
            """, unsafe_allow_html=True)

    # Feature vector visualization
    st.markdown("#### 📊 Feature Vector Visualization")
    feat_tabs = st.tabs(["Video Features", "Audio Features", "Fused Features"])

    with feat_tabs[0]:
        fig_v, ax_v = plt.subplots(figsize=(12, 3))
        ax_v.bar(range(len(video_vec[:100])), video_vec[:100], color="#4a9eff", alpha=0.8, width=1.0)
        ax_v.set_title("VGG16 Video Feature Vector (first 100 dims)", color="white", fontweight="bold")
        ax_v.set_xlabel("Dimension", color="white")
        ax_v.set_ylabel("Value", color="white")
        ax_v.set_facecolor("#1a1a2e")
        fig_v.patch.set_facecolor("#1a1a2e")
        ax_v.tick_params(colors="white")
        for spine in ax_v.spines.values():
            spine.set_color("#333")
        st.pyplot(fig_v)
        plt.close(fig_v)

    with feat_tabs[1]:
        fig_a, ax_a = plt.subplots(figsize=(12, 3))
        ax_a.bar(range(len(audio_vec)), audio_vec, color="#ff6b6b", alpha=0.8, width=1.0)
        ax_a.set_title("Audio Feature Vector", color="white", fontweight="bold")
        ax_a.set_xlabel("Dimension", color="white")
        ax_a.set_ylabel("Value", color="white")
        ax_a.set_facecolor("#1a1a2e")
        fig_a.patch.set_facecolor("#1a1a2e")
        ax_a.tick_params(colors="white")
        for spine in ax_a.spines.values():
            spine.set_color("#333")
        st.pyplot(fig_a)
        plt.close(fig_a)

    with feat_tabs[2]:
        fig_f, ax_f = plt.subplots(figsize=(14, 3))
        colors = (
            ["#4a9eff"] * VGG16_FEATURE_DIM
            + ["#ff6b6b"] * len(audio_vec)
            + ["#00d4aa"] * (len(fused) - VGG16_FEATURE_DIM - len(audio_vec))
        )
        # Show sampled dimensions if too many
        if len(fused) > 200:
            indices = np.linspace(0, len(fused)-1, 200, dtype=int)
            vals = fused[indices]
            c = [colors[i] for i in indices]
        else:
            vals = fused
            c = colors[:len(fused)]
        ax_f.bar(range(len(vals)), vals, color=c, alpha=0.8, width=1.0)
        ax_f.set_title(f"Fused Feature Vector ({len(fused)} dims — sampled view)", color="white", fontweight="bold")
        ax_f.set_xlabel("Dimension (sampled)", color="white")
        ax_f.set_ylabel("Value", color="white")
        ax_f.set_facecolor("#1a1a2e")
        fig_f.patch.set_facecolor("#1a1a2e")
        ax_f.tick_params(colors="white")
        for spine in ax_f.spines.values():
            spine.set_color("#333")
        # Legend
        from matplotlib.patches import Patch
        legend_elems = [
            Patch(facecolor="#4a9eff", label="Video (VGG16)"),
            Patch(facecolor="#ff6b6b", label="Audio"),
            Patch(facecolor="#00d4aa", label="Pose"),
        ]
        ax_f.legend(handles=legend_elems, loc="upper right", fontsize=8,
                    facecolor="#1a1a2e", edgecolor="#333", labelcolor="white")
        st.pyplot(fig_f)
        plt.close(fig_f)

    # ═══════════════════════════════════════════════════════════════════════
    # SECTION 5: PREDICTION OUTPUT
    # ═══════════════════════════════════════════════════════════════════════

    st.markdown("""
    <div class="stage-header">
        <h2>🎯 Stage 5 — Prediction Output</h2>
    </div>
    """, unsafe_allow_html=True)

    if pred_label is not None:
        # Show which model made this prediction
        st.info(f"🤖 **Prediction made by:** {_used_model}")
        pcol1, pcol2 = st.columns(2)

        with pcol1:
            if pred_label == 1:
                st.markdown("""
                <div class="prediction-card prediction-autism">
                    <h1 style="color: white; font-size: 2.2rem;">⚠️ Autism Detected</h1>
                    <p style="color: #f1c40f; font-size: 1.2rem;">The system has identified potential ASD indicators</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="prediction-card prediction-nonautism">
                    <h1 style="color: white; font-size: 2.2rem;">✅ Non-Autism</h1>
                    <p style="color: #82e0aa; font-size: 1.2rem;">No significant ASD indicators detected</p>
                </div>
                """, unsafe_allow_html=True)

        with pcol2:
            st.markdown("#### 📊 Probability Distribution")
            fig_prob, ax_prob = plt.subplots(figsize=(6, 4))
            bars = ax_prob.barh(
                CLASS_NAMES, proba_array,
                color=["#27ae60", "#e74c3c"],
                height=0.5, edgecolor="white", linewidth=0.5,
            )
            for bar, prob in zip(bars, proba_array):
                ax_prob.text(
                    bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                    f"{prob:.1%}", va="center", color="white", fontweight="bold", fontsize=12,
                )
            ax_prob.set_xlim(0, 1.15)
            ax_prob.set_title("Prediction Confidence", color="white", fontweight="bold", fontsize=13)
            ax_prob.set_facecolor("#1a1a2e")
            fig_prob.patch.set_facecolor("#1a1a2e")
            ax_prob.tick_params(colors="white")
            ax_prob.xaxis.label.set_color("white")
            for spine in ax_prob.spines.values():
                spine.set_color("#333")
            plt.tight_layout()
            st.pyplot(fig_prob)
            plt.close(fig_prob)

        # Confidence metric
        st.markdown(f"""
        <div class="metric-card" style="margin-top: 1rem;">
            <h3>Model Confidence</h3>
            <div class="value">{pred_prob:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.error("""
        ❌ **All prediction models failed.**

        The VGG16+LSTM model should always be available. Please check that:
        - The file `Video-Neural-Network-ASD-screening-main/models/autism_data/vgg16_lstm_best.pt` exists
        - All required Python packages are installed (torch, torchvision, cv2)

        To also enable the full multimodal classifier, run:
        ```bash
        cd asd_multimodal_system
        python pipeline.py --train --model rf --max-videos 50
        ```
        """)

    # ── Cleanup temp file ──
    if uploaded_file is not None and video_path:
        try:
            os.unlink(video_path)
        except OSError:
            pass

# ─── FOOTER ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>🧠 ASD Multimodal Detection System — Research Prototype</p>
    <p style="font-size: 0.8rem;">Built with PyTorch, OpenCV, MediaPipe, Librosa, Scikit-learn & Streamlit</p>
</div>
""", unsafe_allow_html=True)
