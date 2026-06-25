"""
Architecture Diagram Generator
Creates a clean, publication-quality system architecture diagram.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

from config import BASE_DIR


def generate_architecture_diagram(output_path=None):
    """Generate a clean system architecture diagram suitable for research presentations."""

    if output_path is None:
        output_path = os.path.join(BASE_DIR, "architecture_diagram.png")

    fig, ax = plt.subplots(1, 1, figsize=(14, 20))
    fig.patch.set_facecolor("#0f0f23")
    ax.set_facecolor("#0f0f23")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 22)
    ax.axis("off")

    # ── Style helpers ──
    def draw_box(x, y, w, h, text, color="#1e3a5f", text_color="white", fontsize=11, alpha=0.95):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3",
            facecolor=color, edgecolor="#4a9eff",
            linewidth=1.5, alpha=alpha,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center",
            fontsize=fontsize, fontweight="bold",
            color=text_color, family="sans-serif",
        )

    def draw_arrow(x1, y1, x2, y2, color="#4a9eff"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>", color=color,
                lw=2, mutation_scale=15,
            ),
        )

    # ── Title ──
    ax.text(
        7, 21.3, "Multimodal ASD Detection System",
        ha="center", va="center", fontsize=18, fontweight="bold",
        color="#4a9eff", family="sans-serif",
    )
    ax.text(
        7, 20.8, "Architecture Pipeline",
        ha="center", va="center", fontsize=13,
        color="#8ab4f8", family="sans-serif",
    )

    # ═══ STAGE 1: Input ═══
    draw_box(4.5, 19.5, 5, 0.8, "📹  User Input Video (MP4)", color="#1a472a", fontsize=12)

    # Arrow down → split into Video & Audio paths
    draw_arrow(7, 19.5, 7, 19.0)

    # ═══ STAGE 2: Split into two branches ═══
    # Video branch (left)
    draw_box(1.0, 17.8, 5, 0.8, "🎞  Frame Extraction (OpenCV)", color="#2d1b4e")
    draw_arrow(7, 19.0, 3.5, 18.6)

    # Audio branch (right)
    draw_box(8.0, 17.8, 5, 0.8, "🔊  Audio Extraction (MoviePy)", color="#4e1b2d")
    draw_arrow(7, 19.0, 10.5, 18.6)

    # ═══ STAGE 3: Video Processing ═══
    draw_arrow(3.5, 17.8, 3.5, 17.2)
    draw_box(1.0, 16.0, 5, 0.8, "🦴  Pose Estimation (MediaPipe)", color="#2d1b4e")
    draw_arrow(3.5, 17.2, 3.5, 16.8)

    # Arrow from Pose to VGG16
    draw_arrow(3.5, 16.0, 3.5, 15.4)
    draw_box(1.0, 14.2, 5, 0.8, "🧠  VGG16 Feature Extraction", color="#2d1b4e")
    draw_arrow(3.5, 15.4, 3.5, 15.0)

    # ═══ STAGE 4: Audio Feature Extraction ═══
    draw_arrow(10.5, 17.8, 10.5, 17.2)

    # Sub-features
    draw_box(8.0, 16.0, 5, 0.8, "MFCC Coefficients", color="#4e1b2d")
    draw_arrow(10.5, 17.2, 10.5, 16.8)

    draw_box(8.0, 14.8, 5, 0.8, "Chroma Features", color="#4e1b2d")
    draw_arrow(10.5, 16.0, 10.5, 15.6)

    draw_box(8.0, 13.6, 5, 0.8, "Mel-Spectrogram", color="#4e1b2d")
    draw_arrow(10.5, 14.8, 10.5, 14.4)

    draw_box(8.0, 12.4, 5, 0.8, "Spectral Contrast", color="#4e1b2d")
    draw_arrow(10.5, 13.6, 10.5, 13.2)

    # ═══ Video features output ═══
    draw_box(1.0, 12.8, 5, 0.8, "Video Feature Vectors", color="#1e3a5f")
    draw_arrow(3.5, 14.2, 3.5, 13.6)

    # Pose features
    draw_box(1.0, 11.4, 5, 0.8, "Pose Keypoint Features", color="#1e3a5f")
    # Arrow from pose estimation down
    ax.annotate(
        "", xy=(2, 12.2), xytext=(2, 16.0),
        arrowprops=dict(arrowstyle="-|>", color="#4a9eff", lw=1.5, ls="--", mutation_scale=12),
    )

    # Audio features output
    draw_box(8.0, 11.4, 5, 0.8, "Audio Feature Vectors", color="#1e3a5f")
    draw_arrow(10.5, 12.4, 10.5, 12.2)

    # ═══ STAGE 5: Feature Fusion ═══
    draw_box(3.5, 9.6, 7, 1.0, "🔗  FEATURE FUSION\n(Concatenation)", color="#3a1e5f", fontsize=13)
    draw_arrow(3.5, 11.4, 5.5, 10.6)
    draw_arrow(3.5, 12.8, 6.0, 10.6)
    draw_arrow(10.5, 11.4, 8.5, 10.6)

    # ═══ STAGE 6: Classifier ═══
    draw_arrow(7, 9.6, 7, 9.0)
    draw_box(3.5, 7.6, 7, 1.0, "🤖  ML CLASSIFIER\n(SVM / Random Forest / Neural Net)", color="#5f3a1e", fontsize=11)
    draw_arrow(7, 9.0, 7, 8.6)

    # ═══ STAGE 7: Prediction ═══
    draw_arrow(7, 7.6, 7, 7.0)

    # Two output boxes
    draw_box(2.5, 5.6, 4, 1.0, "✅  Non-Autism\nDetected", color="#1a472a", fontsize=12)
    draw_box(7.5, 5.6, 4, 1.0, "⚠️  Autism\nDetected", color="#a93226", fontsize=12)
    draw_arrow(7, 7.0, 4.5, 6.6)
    draw_arrow(7, 7.0, 9.5, 6.6)

    # ═══ Probability bar ═══
    draw_box(3.5, 4.2, 7, 0.8, "📊  Prediction Probability Score", color="#1e3a5f", fontsize=11)
    draw_arrow(7, 5.6, 7, 5.0)

    # ═══ Legend ═══
    legend_y = 3.0
    ax.text(1.5, legend_y, "Legend:", fontsize=10, fontweight="bold", color="white")
    patches = [
        mpatches.Patch(color="#2d1b4e", label="Video Processing"),
        mpatches.Patch(color="#4e1b2d", label="Audio Processing"),
        mpatches.Patch(color="#1e3a5f", label="Feature Vectors"),
        mpatches.Patch(color="#3a1e5f", label="Fusion"),
        mpatches.Patch(color="#5f3a1e", label="Classification"),
    ]
    legend = ax.legend(
        handles=patches, loc="lower center", ncol=5,
        fontsize=9, frameon=True, facecolor="#1a1a2e",
        edgecolor="#4a9eff", labelcolor="white",
        bbox_to_anchor=(0.5, 0.05),
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Architecture diagram saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_architecture_diagram()
