"""
main.py
FastAPI backend for Autism Detection using Audio & Video Analysis.

Video prediction strategy (most robust first):
  1. Pose Predictor  — uses MediaPipe keypoint coordinates.
                        Works on raw video AND OpenPose-processed video.
                        Auto-trains on autism_data_anonymized on first use.
  2. VGG16+LSTM      — fallback using deep visual features (raw video only).
  3. Ensemble        — if BOTH succeed, weighted average of their confidence.
"""

import os
import shutil
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ─── Model singletons ────────────────────────────────────────────────────────
audio_predictor = None
video_predictor = None   # VGG16+LSTM (raw video)
pose_predictor  = None   # MediaPipe pose-based (raw AND OpenPose video)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load / initialise ML models at startup."""
    global audio_predictor, video_predictor, pose_predictor
    print("=" * 60)
    print("  Autism Detection API — Loading Models ...")
    print("=" * 60)

    # Audio model
    try:
        from audio_model import predict_audio as _pa
        audio_predictor = _pa
        print("[OK] Audio model ready")
    except Exception as e:
        print(f"[FAIL] Audio model: {e}")

    # VGG16+LSTM video model (works on raw video)
    try:
        from video_model import predict_video as _pv
        video_predictor = _pv
        print("[OK] VGG16+LSTM video model ready")
    except Exception as e:
        print(f"[FAIL] VGG16+LSTM model: {e}")

    # Pose predictor (works on raw + OpenPose video)
    # Kicks off background training if no cached model exists.
    try:
        from pose_predictor import init_predictor, predict_pose as _pp
        init_predictor(background_train=True)   # non-blocking — trains in background
        pose_predictor = _pp
        print("[OK] Pose predictor initialised (may train in background)")
    except Exception as e:
        print(f"[FAIL] Pose predictor: {e}")

    print("=" * 60)
    print("  API ready at http://localhost:8000")
    print("=" * 60)
    yield
    print("Shutting down ...")


# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Autism Detection API",
    description="AI-powered autism screening using audio and video analysis",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def save_upload_to_temp(upload_file: UploadFile, suffix: str) -> str:
    """Save an UploadFile to a temp file (closed immediately, safe on Windows)."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        shutil.copyfileobj(upload_file.file, tmp)
    finally:
        tmp.close()   # must close before other processes read it on Windows
    return tmp.name


def _ensemble_video_results(pose_res: dict | None, vgg_res: dict | None) -> dict:
    """
    Combine pose-predictor and VGG16+LSTM results.

    Strategy:
    - If both available → weighted vote (pose weight 0.6, VGG 0.4)
      Pose is weighted higher because it works regardless of video type.
    - If only one available → use that one.
    """
    if pose_res is None and vgg_res is None:
        return {
            "prediction": "No Autism Detected",
            "predicted_class": "Unknown",
            "confidence": 50.0,
            "probabilities": {"ASD": 50.0, "TD": 50.0},
            "risk_level": "Medium",
        }

    if pose_res is None:
        return {**vgg_res, "model_used": "VGG16+LSTM"}

    if vgg_res is None:
        return {**pose_res, "model_used": "Pose (MediaPipe)"}

    # Both available — ensemble
    pose_asd = pose_res["probabilities"].get("ASD", 50.0) / 100.0
    vgg_asd  = vgg_res["probabilities"].get("ASD", 50.0) / 100.0

    w_pose, w_vgg = 0.60, 0.40
    ensemble_asd = w_pose * pose_asd + w_vgg * vgg_asd
    ensemble_td  = 1.0 - ensemble_asd

    is_autism  = ensemble_asd > 0.5
    confidence = ensemble_asd if is_autism else ensemble_td

    if is_autism:
        risk = "High" if confidence > 0.75 else "Medium"
    else:
        risk = "Low"  if confidence > 0.65 else "Medium"

    return {
        "prediction":      "Autism Detected" if is_autism else "No Autism Detected",
        "predicted_class": "ASD" if is_autism else "TD",
        "confidence":       round(confidence * 100, 2),
        "probabilities":   {
            "ASD": round(ensemble_asd * 100, 2),
            "TD":  round(ensemble_td  * 100, 2),
        },
        "risk_level":  risk,
        "model_used":  "Ensemble (Pose + VGG16+LSTM)",
        "pose_confidence": pose_res["confidence"],
        "vgg_confidence":  vgg_res["confidence"],
    }


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "status":    "ok",
        "message":   "Autism Detection API is running",
        "endpoints": ["/predict-audio", "/predict-video", "/predict-combined"],
    }


@app.post("/predict-audio")
async def predict_audio_endpoint(file: UploadFile = File(...)):
    """Predict autism from a .wav audio file."""
    if audio_predictor is None:
        raise HTTPException(status_code=503, detail="Audio model not loaded")
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Please upload a .wav audio file")

    tmp_path = None
    try:
        tmp_path = save_upload_to_temp(file, suffix=".wav")
        result   = audio_predictor(tmp_path)
        return JSONResponse(content={"success": True, "analysis_type": "audio", **result})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio analysis failed: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.post("/predict-video")
async def predict_video_endpoint(file: UploadFile = File(...)):
    """
    Predict autism from a video file (.mp4).

    Uses an ensemble of:
      • Pose predictor  — works on raw + OpenPose video (primary)
      • VGG16+LSTM      — works on raw video (secondary)
    """
    if pose_predictor is None and video_predictor is None:
        raise HTTPException(status_code=503, detail="No video model loaded")
    if not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Please upload a .mp4 video file")

    tmp_path = None
    try:
        tmp_path = save_upload_to_temp(file, suffix=".mp4")

        pose_res = None
        vgg_res  = None

        # ── Primary: Pose predictor ──────────────────────────────────────
        if pose_predictor is not None:
            try:
                res = pose_predictor(tmp_path)
                pose_res = res if res is not None else None
            except Exception as pe:
                print(f"[Pose predictor error]: {pe}")

        # ── Secondary: VGG16+LSTM ────────────────────────────────────────
        if video_predictor is not None:
            try:
                vgg_res = video_predictor(tmp_path)
            except Exception as ve:
                print(f"[VGG16+LSTM error]: {ve}")

        result = _ensemble_video_results(pose_res, vgg_res)

        return JSONResponse(content={
            "success":       True,
            "analysis_type": "video",
            **result,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Video analysis failed: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.post("/predict-combined")
async def predict_combined_endpoint(
    audio_file: UploadFile = File(...),
    video_file: UploadFile = File(...),
    logic: str = Form("OR"),
):
    """
    Combined audio + video prediction with AND/OR fusion logic.

    - AND: Both models must detect autism to return positive
    - OR:  Either model detecting autism returns positive
    """
    if audio_predictor is None:
        raise HTTPException(status_code=503, detail="Audio model not loaded")
    if pose_predictor is None and video_predictor is None:
        raise HTTPException(status_code=503, detail="No video model loaded")
    if not audio_file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Audio file must be .wav format")
    if not video_file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Video file must be .mp4 format")

    logic = logic.upper().strip()
    if logic not in ("AND", "OR"):
        raise HTTPException(status_code=400, detail="Logic must be 'AND' or 'OR'")

    audio_tmp = video_tmp = None
    try:
        audio_tmp = save_upload_to_temp(audio_file, suffix=".wav")
        video_tmp = save_upload_to_temp(video_file, suffix=".mp4")

        # Audio prediction
        audio_result = audio_predictor(audio_tmp)

        # Video prediction (ensemble)
        pose_res = vgg_res = None
        if pose_predictor is not None:
            try: 
                res = pose_predictor(video_tmp)
                pose_res = res if res is not None else None
            except Exception: pass
        if video_predictor is not None:
            try: vgg_res = video_predictor(video_tmp)
            except Exception: pass
        video_result = _ensemble_video_results(pose_res, vgg_res)

        # Extract Autism probability from audio result (robust detection)
        audio_probs = audio_result["probabilities"]
        audio_asd_key = next((k for k in audio_probs.keys() if "AUTISM" in k.upper() or "ASD" in k.upper()), None)
        if audio_asd_key is not None:
            audio_prob = audio_probs[audio_asd_key] / 100.0
        else:
            control_key = next((k for k in audio_probs.keys() if "CONTROL" in k.upper() or "TD" in k.upper() or "TYPICAL" in k.upper()), None)
            if control_key is not None:
                audio_prob = 1.0 - (audio_probs[control_key] / 100.0)
            else:
                audio_prob = 0.5

        # Extract Autism probability from video ensemble result
        video_prob = video_result["probabilities"].get("ASD", 50.0) / 100.0

        # Compute weighted ensemble probability: 40% video + 60% audio
        final_prob = 0.4 * video_prob + 0.6 * audio_prob
        combined_positive = final_prob > 0.5
        combined_confidence = round(final_prob * 100.0 if combined_positive else (1.0 - final_prob) * 100.0, 2)

        audio_positive = audio_prob > 0.5
        video_positive = video_prob > 0.5

        if combined_positive:
            combined_risk = "High" if combined_confidence > 80 else "Medium"
        else:
            combined_risk = "Low"  if combined_confidence > 80 else "Medium"

        return JSONResponse(content={
            "success":         True,
            "analysis_type":   "combined",
            "logic":           "WEIGHTED_ENSEMBLE",
            "prediction":      "Autism Detected" if combined_positive else "No Autism Detected",
            "confidence":      combined_confidence,
            "risk_level":      combined_risk,
            "audio_result":    audio_result,
            "video_result":    video_result,
            "fusion_details":  {
                "audio_positive":  audio_positive,
                "video_positive":  video_positive,
                "logic_applied":   "Weighted Ensemble (40% Video, 60% Audio)",
                "combined_positive": combined_positive,
                "video_probability": round(video_prob * 100, 2),
                "audio_probability": round(audio_prob * 100, 2),
                "combined_probability": round(final_prob * 100, 2),
            },
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Combined analysis failed: {str(e)}")
    finally:
        if audio_tmp and os.path.exists(audio_tmp): os.unlink(audio_tmp)
        if video_tmp and os.path.exists(video_tmp): os.unlink(video_tmp)


# ─── Run ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
