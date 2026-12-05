"""FastAPI backend for the React frontend: predict + explain + localize +
chat over the 5 trained modality models.

Four endpoints:
  POST /api/predict   multipart file + modality -> {session_id, label, confidence}
  POST /api/explain    multipart file + modality + session_id? -> {label, heatmap_overlay_data_url, ...}
  POST /api/localize   multipart file + modality + session_id? -> {mask_overlay_data_url, ...}
  POST /api/chat       multipart {session_id?, question, image?} -> {session_id, answer}

Sessions are an in-memory dict (fine for a single-process demo; a
restart drops them). The LLM only ever sees the structured prediction
and derived evidence, never the raw file, same contract as
chat.assistant.ChatSession. When explain/localize are called with the
session_id /api/predict returned, their results are folded into that
session's evidence (roadmap Phase 4) so later chat answers can ground on
them too, not just the original prediction.
"""

import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from chat.assistant import ChatSession
from router.bootstrap import register_all
from router.registry import (
    EXPLAIN_REGISTRY,
    LOCALIZE_REGISTRY,
    available_explain_modalities,
    available_localize_modalities,
)

app = FastAPI(title="Medical Imaging AI Suite API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSIONS: dict[str, ChatSession] = {}
MODALITIES = ["xray", "ct", "mri", "ultrasound", "ecg"]


@app.get("/api/health")
def health():
    register_all()
    return {
        "status": "ok",
        "modalities": MODALITIES,
        "explain_modalities": available_explain_modalities(),
        "localize_modalities": available_localize_modalities(),
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), modality: str = Form(...)):
    if modality not in MODALITIES:
        raise HTTPException(400, f"Unknown modality '{modality}', expected one of {MODALITIES}")

    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        session = ChatSession(modality, tmp_path)
    except Exception as exc:
        raise HTTPException(500, f"Prediction failed: {exc}") from exc

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = session
    return {
        "session_id": session_id,
        "modality": modality,
        "label": session.prediction["label"],
        "confidence": session.prediction["confidence"],
        "probabilities": session.prediction.get("probabilities"),
        "model_version": session.prediction.get("model_version"),
        "calibrated_confidence": session.prediction.get("calibrated_confidence"),
        "uncertainty_flag": session.prediction.get("uncertainty_flag"),
    }


@app.post("/api/explain")
async def explain(
    file: UploadFile = File(...),
    modality: str = Form(...),
    session_id: str | None = Form(None),
):
    register_all()
    if modality not in EXPLAIN_REGISTRY:
        raise HTTPException(
            400,
            f"Grad-CAM isn't available for '{modality}' yet, only for "
            f"{available_explain_modalities()}. CT (3-D volume) and ECG (1-D signal) "
            "need a different attribution method than 2-D Grad-CAM.",
        )

    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = EXPLAIN_REGISTRY[modality](tmp_path)
    except Exception as exc:
        raise HTTPException(500, f"Explain failed: {exc}") from exc

    overlay_b64 = result.pop("heatmap_overlay_png_base64")
    session = SESSIONS.get(session_id) if session_id else None
    if session is not None:
        session.attach_explain(result)
    return {
        "modality": modality,
        "heatmap_overlay_data_url": f"data:image/png;base64,{overlay_b64}",
        **result,
    }


@app.post("/api/localize")
async def localize(
    file: UploadFile = File(...),
    modality: str = Form(...),
    session_id: str | None = Form(None),
):
    register_all()
    if modality not in LOCALIZE_REGISTRY:
        raise HTTPException(
            400,
            f"Lesion localization isn't available for '{modality}' yet, only for "
            f"{available_localize_modalities()}. See docs/LOCALIZATION_NOTES.md for which "
            "datasets actually ship ground-truth masks.",
        )

    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = LOCALIZE_REGISTRY[modality](tmp_path)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"Localize failed: {exc}") from exc

    overlay_b64 = result.pop("mask_overlay_png_base64")
    session = SESSIONS.get(session_id) if session_id else None
    if session is not None:
        session.attach_localize(result)
    return {
        "modality": modality,
        "mask_overlay_data_url": f"data:image/png;base64,{overlay_b64}",
        **result,
    }


@app.post("/api/chat")
async def chat(
    question: str = Form(...),
    session_id: str | None = Form(None),
    image: UploadFile | None = File(None),
):
    session = SESSIONS.get(session_id) if session_id else None
    if session_id and session is None:
        raise HTTPException(404, "Unknown session_id, run /api/predict first")
    if session is None:
        session = ChatSession()
        session_id = str(uuid.uuid4())
        SESSIONS[session_id] = session

    image_data = None
    if image is not None:
        if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(415, "Choose a JPEG, PNG, or WebP image")
        image_data = await image.read(10 * 1024 * 1024 + 1)
        if len(image_data) > 10 * 1024 * 1024:
            raise HTTPException(413, "Images must be 10 MB or smaller")

    answer = session.ask(question, image_data)
    return {"session_id": session_id, "answer": answer}
