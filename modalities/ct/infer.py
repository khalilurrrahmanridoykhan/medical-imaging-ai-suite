"""Inference for the CT lung-nodule malignancy classifier.

Input contract: a .npy file containing a single pre-cropped 28x28x28
nodule-candidate voxel patch (the same format NoduleMNIST3D uses), not an
arbitrary whole CT scan or slice. Downloads trained weights from Hugging
Face Hub on first use and exposes predict(path) -> {"label", "confidence", "probabilities", "model_version", "calibrated_confidence", "calibrated_probabilities", "uncertainty_flag"},
plus explain(path) -> {..., "method": "integrated_gradients", "heatmap_overlay_png_base64", "limitation"}
(a 3-D volume has no 2-D conv grid for Grad-CAM's hook, so Integrated
Gradients is used here instead - see explainability/integrated_gradients.py).
"""

import json
from pathlib import Path

import numpy as np
import torch

from common.calibration import calibrate_single_prediction
from explainability.integrated_gradients import (
    integrated_gradients,
    render_volume_overlay,
    to_base64_png,
)
from modalities.ct.model import build_model

WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"
MODEL_PATH = WEIGHTS_DIR / "ct_model.pt"
METADATA_PATH = WEIGHTS_DIR / "ct_metadata.json"

HF_REPO = "khalilurrahmanridoykhan/medical-imaging-ai-suite-weights"

_model = None
_metadata = None


def _ensure_weights() -> None:
    if MODEL_PATH.exists() and METADATA_PATH.exists():
        return
    from huggingface_hub import hf_hub_download

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_model = hf_hub_download(repo_id=HF_REPO, filename="ct/ct_model.pt")
    downloaded_meta = hf_hub_download(repo_id=HF_REPO, filename="ct/metadata.json")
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
    volume = np.load(input_path).astype("float32") / 255.0
    tensor = torch.from_numpy(volume)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.unsqueeze(0)  # batch dim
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
    """Integrated Gradients over the raw voxel input. See
    explainability/integrated_gradients.py for the method and its
    limitations."""
    _load()
    volume = np.load(input_path).astype("float32") / 255.0
    tensor = torch.from_numpy(volume)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.unsqueeze(0)  # batch dim, matches predict()

    result = integrated_gradients(_model, tensor, target_class=target_class)
    volume_3d = volume[0] if volume.ndim == 4 else volume  # drop channel dim if present
    overlay = render_volume_overlay(volume_3d, result["attributions"][0])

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
            "Integrated Gradients shows which voxels most influenced this prediction, "
            "max-projected across depth for display; it is not a verified lesion "
            "location or a causal explanation of disease. This project's own CT model "
            "has the weakest test performance of the five (67% malignant-class "
            "sensitivity, see docs/BASELINE_REPORT.md), so this attribution is on an "
            "already-unreliable classifier."
        ),
    }
