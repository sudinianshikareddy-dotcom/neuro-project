"""
Audio Processing Module — Audio Extraction & Feature Computation
Extracts audio from video and computes MFCC, Chroma, Spectrogram, Spectral Contrast.
"""
import os
import warnings
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import AUDIO_SR, N_MFCC, N_CHROMA, N_MELS, HOP_LENGTH, TEMP_DIR

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def extract_audio_from_video(video_path, output_wav_path=None):
    """
    Extract audio from an MP4 video file using moviepy.
    Returns the path to the WAV file.
    """
    if output_wav_path is None:
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_wav_path = os.path.join(TEMP_DIR, f"{base}_audio.wav")

    try:
        from moviepy.editor import VideoFileClip
        clip = VideoFileClip(video_path)
        if clip.audio is None:
            clip.close()
            return None
        clip.audio.write_audiofile(output_wav_path, fps=AUDIO_SR, logger=None)
        clip.close()
        return output_wav_path
    except Exception as e:
        print(f"[WARNING] Audio extraction failed: {e}")
        return None


def load_audio(wav_path, sr=AUDIO_SR):
    """Load audio from WAV file."""
    try:
        audio, sr = librosa.load(wav_path, sr=sr)
        return audio, sr
    except Exception as e:
        print(f"[WARNING] Could not load audio: {e}")
        return None, sr


def compute_mfcc(audio, sr=AUDIO_SR, n_mfcc=N_MFCC):
    """Compute MFCC features. Returns (n_mfcc, time_steps) array."""
    if audio is None or len(audio) == 0:
        return np.zeros((n_mfcc, 1))
    return librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, hop_length=HOP_LENGTH)


def compute_chroma(audio, sr=AUDIO_SR, n_chroma=N_CHROMA):
    """Compute Chroma features. Returns (n_chroma, time_steps) array."""
    if audio is None or len(audio) == 0:
        return np.zeros((n_chroma, 1))
    return librosa.feature.chroma_stft(y=audio, sr=sr, n_chroma=n_chroma, hop_length=HOP_LENGTH)


def compute_mel_spectrogram(audio, sr=AUDIO_SR, n_mels=N_MELS):
    """Compute Mel spectrogram. Returns (n_mels, time_steps) array."""
    if audio is None or len(audio) == 0:
        return np.zeros((n_mels, 1))
    S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels, hop_length=HOP_LENGTH)
    return librosa.power_to_db(S, ref=np.max)


def compute_spectral_contrast(audio, sr=AUDIO_SR):
    """Compute Spectral Contrast. Returns (7, time_steps) array."""
    if audio is None or len(audio) == 0:
        return np.zeros((7, 1))
    return librosa.feature.spectral_contrast(y=audio, sr=sr, hop_length=HOP_LENGTH)


def extract_audio_feature_vector(audio, sr=AUDIO_SR):
    """
    Compute all audio features and return a single fixed-length feature vector.
    Uses mean + std aggregation over time for each feature type.
    Returns a 1D numpy array.
    """
    if audio is None or len(audio) == 0:
        # Return zeros if no audio
        return np.zeros(N_MFCC * 2 + N_CHROMA * 2 + 7 * 2)

    mfcc = compute_mfcc(audio, sr)
    chroma = compute_chroma(audio, sr)
    spectral_contrast = compute_spectral_contrast(audio, sr)

    # Aggregate: mean and std over time axis
    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(chroma, axis=1),
        np.std(chroma, axis=1),
        np.mean(spectral_contrast, axis=1),
        np.std(spectral_contrast, axis=1),
    ])
    return features


def extract_audio_features(video_path):
    """
    Full audio processing pipeline for a video.
    Returns:
        feature_vector: 1D numpy array (fixed length)
        raw_audio: audio signal (for visualization)
        sr: sample rate
        mfcc: MFCC matrix
        chroma: Chroma matrix
        mel_spec: Mel spectrogram matrix
        spectral_contrast: Spectral contrast matrix
    """
    wav_path = extract_audio_from_video(video_path)

    if wav_path is None or not os.path.exists(wav_path if wav_path else ""):
        dummy_vec = np.zeros(N_MFCC * 2 + N_CHROMA * 2 + 7 * 2)
        return dummy_vec, None, AUDIO_SR, None, None, None, None

    audio, sr = load_audio(wav_path)

    if audio is None or len(audio) == 0:
        dummy_vec = np.zeros(N_MFCC * 2 + N_CHROMA * 2 + 7 * 2)
        return dummy_vec, None, sr, None, None, None, None

    feature_vector = extract_audio_feature_vector(audio, sr)
    mfcc = compute_mfcc(audio, sr)
    chroma = compute_chroma(audio, sr)
    mel_spec = compute_mel_spectrogram(audio, sr)
    spectral_contrast = compute_spectral_contrast(audio, sr)

    # Clean up temp WAV file
    try:
        os.remove(wav_path)
    except OSError:
        pass

    return feature_vector, audio, sr, mfcc, chroma, mel_spec, spectral_contrast


# ─── VISUALIZATION HELPERS ───────────────────────────────────────────────────

def plot_waveform(audio, sr):
    """Create a waveform plot. Returns matplotlib figure."""
    fig, ax = plt.subplots(figsize=(10, 3))
    if audio is not None and len(audio) > 0:
        times = np.arange(len(audio)) / sr
        ax.plot(times, audio, color="#00d4aa", linewidth=0.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
    ax.set_title("Audio Waveform", fontweight="bold")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#333")
    plt.tight_layout()
    return fig


def plot_mfcc(mfcc_data, sr):
    """Create MFCC heatmap. Returns matplotlib figure."""
    fig, ax = plt.subplots(figsize=(10, 4))
    if mfcc_data is not None:
        img = ax.imshow(mfcc_data, aspect="auto", origin="lower", cmap="magma")
        fig.colorbar(img, ax=ax, label="MFCC")
    ax.set_title("MFCC Features", fontweight="bold")
    ax.set_xlabel("Time Frame")
    ax.set_ylabel("MFCC Coefficient")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#333")
    plt.tight_layout()
    return fig


def plot_chroma(chroma_data, sr):
    """Create Chroma features plot. Returns matplotlib figure."""
    fig, ax = plt.subplots(figsize=(10, 4))
    if chroma_data is not None:
        img = ax.imshow(chroma_data, aspect="auto", origin="lower", cmap="coolwarm")
        fig.colorbar(img, ax=ax, label="Chroma")
    ax.set_title("Chroma Features", fontweight="bold")
    ax.set_xlabel("Time Frame")
    ax.set_ylabel("Pitch Class")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#333")
    plt.tight_layout()
    return fig


def plot_mel_spectrogram(mel_spec, sr):
    """Create Mel-spectrogram plot. Returns matplotlib figure."""
    fig, ax = plt.subplots(figsize=(10, 4))
    if mel_spec is not None:
        img = ax.imshow(mel_spec, aspect="auto", origin="lower", cmap="inferno")
        fig.colorbar(img, ax=ax, label="dB")
    ax.set_title("Mel-Spectrogram", fontweight="bold")
    ax.set_xlabel("Time Frame")
    ax.set_ylabel("Mel Band")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#333")
    plt.tight_layout()
    return fig


def plot_spectral_contrast(sc_data, sr):
    """Create Spectral Contrast plot. Returns matplotlib figure."""
    fig, ax = plt.subplots(figsize=(10, 4))
    if sc_data is not None:
        img = ax.imshow(sc_data, aspect="auto", origin="lower", cmap="viridis")
        fig.colorbar(img, ax=ax, label="Contrast")
    ax.set_title("Spectral Contrast", fontweight="bold")
    ax.set_xlabel("Time Frame")
    ax.set_ylabel("Frequency Band")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#333")
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = r"..\autism_data_anonymized\training_set\ASD\Subj_10_part_1.mp4"

    feat_vec, audio, sr, mfcc, chroma, mel_spec, sc = extract_audio_features(path)
    print(f"Audio feature vector shape: {feat_vec.shape}")
    print(f"Audio signal length: {len(audio) if audio is not None else 0} samples")
