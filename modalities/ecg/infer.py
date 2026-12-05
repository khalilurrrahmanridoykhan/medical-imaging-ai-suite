"""Inference for the ECG heartbeat arrhythmia classifier.

Input contract: a .npy file containing a single pre-segmented 187-sample
heartbeat waveform (the same format the MIT-BIH/Kachuee preprocessing
uses), not a raw multi-beat ECG strip or an image/DICOM file. Downloads
trained weights from Hugging Face Hub on first use, unless a copy already
exists locally in weights/. Exposes
predict(path) -> {"label": str, "confidence": float, "probabilities": dict, "model_version": str, "calibrated_confidence": float, "calibrated_probabilities": dict, "uncertainty_flag": str},
plus explain(path) -> {..., "method": "integrated_gradients", "heatmap_overlay_png_base64", "limitation"}
(a 1-D signal has no 2-D conv grid for Grad-CAM's hook, so Integrated
Gradients is used here instead - see explainability/integrated_gradients.py).
"""

import json
from pathlib import Path

import numpy as np
import torch

from common.calibration import calibrate_single_prediction
from explainability.integrated_gradients import (
    integrated_gradients,
    render_waveform_overlay,
    to_base64_png,
)
from modalities.ecg.model import build_model

WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"
MODEL_PATH = WEIGHTS_DIR / "ecg_model.pt"
METADATA_PATH = WEIGHTS_DIR / "ecg_metadata.json"

HF_REPO = "khalilurrahmanridoykhan/medical-imaging-ai-suite-weights"

_model = None
_metadata = None


def _ensure_weights() -> None:
    if MODEL_PATH.exists() and METADATA_PATH.exists():
        return
    from huggingface_hub import hf_hub_download

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_model = hf_hub_download(repo_id=HF_REPO, filename="ecg/ecg_model.pt")
    downloaded_meta = hf_hub_download(repo_id=HF_REPO, filename="ecg/metadata.json")
    Path(downloaded_model).replace(MODEL_PATH)
    Path(downloaded_meta).replace(METADATA_PATH)


def _load() -> None:
    global _model, _metadata
    if _model is not None:
        return
    _ensure_weights()
    _metadata = json.loads(METADATA_PATH.read_text())
    _model = build_model(num_classes=len(_metadata["classes"]))
    _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    _model.eval()


def predict(input_path: str) -> dict:
    _load()
    signal = np.load(input_path).astype("float32").reshape(-1)
    tensor = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)  # (1, 1, 187)
    with torch.no_grad():
        logits = _model(tensor)[0]
        probs = torch.softmax(logits, dim=0)
    idx = int(probs.argmax())
    return {
        "label": _metadata["classes"][idx],
        "confidence": float(probs[idx]),
        "probabilities": dict(zip(_metadata["classes"], (float(p) for p in probs))),
        "model_version": _metadata.get("model_version", "1.0.0"),
        **calibrate_single_prediction(logits, _metadata["classes"], _metadata),
    }


def explain(input_path: str, target_class: int | None = None) -> dict:
    """Integrated Gradients over the raw waveform input. See
    explainability/integrated_gradients.py for the method and its
    limitations."""
    _load()
    signal = np.load(input_path).astype("float32").reshape(-1)
    tensor = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)  # (1, 1, 187), matches predict()

    result = integrated_gradients(_model, tensor, target_class=target_class)
    overlay = render_waveform_overlay(signal, result["attributions"][0])

    classes = _metadata["classes"]
    idx = result["target_class"]
    return {
        "label": classes[idx],
        "confidence": float(result["probabilities"][idx]),
        "probabilities": dict(zip(classes, (float(p) for p in result["probabilities"]))),
        "model_version": _metadata.get("model_version", "1.0.0"),
        "method": "integrated_gradients",
        "target_class": classes[idx],
        "heatmap_overlay_png_base64": to_base64_png(overlay),
        "limitation": (
            "Integrated Gradients shows which samples of the 187-point waveform most "
            "influenced this prediction (colored strip, brighter = higher attribution); "
            "it is not a verified clinical finding or a causal explanation of the "
            "underlying rhythm."
        ),
    }
