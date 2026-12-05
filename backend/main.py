"""FastAPI backend for the React frontend: predict + explain + localize +
chat + report over the 5 trained modality models.

Five endpoints:
  POST /api/predict   multipart file + modality -> {session_id, label, confidence}
  POST /api/explain    multipart file + modality + session_id? -> {label, heatmap_overlay_data_url, ...}
  POST /api/localize   multipart file + modality + session_id? -> {mask_overlay_data_url, ...}
  POST /api/chat       multipart {session_id?, question, image?} -> {session_id, answer}
  GET  /api/report/{session_id} -> {generated_at, markdown}

Sessions are an in-memory dict (fine for a single-process demo; a
restart drops them). The LLM only ever sees the structured prediction
and derived evidence, never the raw file, same contract as
chat.assistant.ChatSession. When explain/localize are called with the
session_id /api/predict returned, their results are folded into that
session's evidence (roadmap Phase 4) so later chat answers, and the
Phase 5 case report below, can ground on them too, not just the
original prediction.

Every predict/explain/localize call is additionally appended to
logs/audit.jsonl (roadmap Phase 5) - never the raw image, only a SHA-256
fingerprint of it plus the structured result - for later traceability;
see common/audit.py and scripts/audit_report.py.
"""

import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from chat.assistant import ChatSession
from common.audit import log_event, sha256_bytes
from common.grounding_eval import numeric_consistency
from common.report import build_case_report, render_case_report_markdown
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

    input_hash = sha256_bytes(Path(tmp_path).read_bytes())
    try:
        session = ChatSession(modality, tmp_path)
    except Exception as exc:
        log_event("predict", modality=modality, input_sha256=input_hash, error=str(exc))
        raise HTTPException(500, f"Prediction failed: {exc}") from exc

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = session
    log_event(
        "predict",
        session_id=session_id,
        modality=modality,
        input_sha256=input_hash,
        label=session.prediction["label"],
        confidence=session.prediction["confidence"],
        calibrated_confidence=session.prediction.get("calibrated_confidence"),
        uncertainty_flag=session.prediction.get("uncertainty_flag"),
        model_version=session.prediction.get("model_version"),
    )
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
            f"Explainability isn't available for '{modality}'. Available modalities: "
            f"{available_explain_modalities()}.",
        )

    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    input_hash = sha256_bytes(Path(tmp_path).read_bytes())
    try:
        result = EXPLAIN_REGISTRY[modality](tmp_path)
    except Exception as exc:
        log_event("explain", session_id=session_id, modality=modality, input_sha256=input_hash, error=str(exc))
        raise HTTPException(500, f"Explain failed: {exc}") from exc

    session = SESSIONS.get(session_id) if session_id else None
    if session is not None:
        # Attach before popping the image below: attach_explain keeps its
        # own copy of the base64 (for the Phase 5 report) and strips it
        # from the text evidence it builds for the chat LLM.
        session.attach_explain(result)
    log_event(
        "explain",
        session_id=session_id,
        modality=modality,
        input_sha256=input_hash,
        target_class=result.get("target_class"),
    )

    overlay_b64 = result.pop("heatmap_overlay_png_base64")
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

    input_hash = sha256_bytes(Path(tmp_path).read_bytes())
    try:
        result = LOCALIZE_REGISTRY[modality](tmp_path)
    except FileNotFoundError as exc:
        log_event("localize", session_id=session_id, modality=modality, input_sha256=input_hash, error=str(exc))
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        log_event("localize", session_id=session_id, modality=modality, input_sha256=input_hash, error=str(exc))
        raise HTTPException(500, f"Localize failed: {exc}") from exc

    session = SESSIONS.get(session_id) if session_id else None
    if session is not None:
        # Same ordering reason as /api/explain above.
        session.attach_localize(result)
    log_event(
        "localize",
        session_id=session_id,
        modality=modality,
        input_sha256=input_hash,
        lesion_area_fraction=result.get("lesion_area_fraction"),
    )

    overlay_b64 = result.pop("mask_overlay_png_base64")
    return {
        "modality": modality,
        "mask_overlay_data_url": f"data:image/png;base64,{overlay_b64}",
        **result,
    }


@app.get("/api/report/{session_id}")
def report(session_id: str):
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(404, "Unknown session_id, run /api/predict first")
    if session.modality is None:
        raise HTTPException(400, "Standalone chat sessions have no prediction to report on")

    case_report = build_case_report(
        session.modality,
        session.prediction,
        session.model_evidence,
        explain_result=session.explain_result,
        localize_result=session.localize_result,
        explain_image_b64=session.explain_image_b64,
        localize_image_b64=session.localize_image_b64,
        audit_id=session_id,
    )
    return {
        "generated_at": case_report["generated_at"],
        "markdown": render_case_report_markdown(case_report),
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
    # How many of the answer's own numeric claims actually trace back to
    # the EVIDENCE block it was given - an automatable stand-in for the
    # roadmap's "evidence consistency / unsupported-claim rate" metric
    # (see common/grounding_eval.py; not a substitute for human review).
    consistency = numeric_consistency(answer, session.history[0]["content"])
    # Audit the fact a question was asked, not its content: the question
    # text may contain whatever the user typed, including things they'd
    # reasonably not want in a durable log.
    log_event(
        "chat",
        session_id=session_id,
        modality=session.modality,
        question_length=len(question),
        has_image=image_data is not None,
        numeric_claims=consistency["total_claims"],
        numeric_consistency_rate=consistency["consistency_rate"],
    )
    return {"session_id": session_id, "answer": answer}
