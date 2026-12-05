"""Inference for the breast ultrasound lesion classifier.

Downloads trained weights from Hugging Face Hub on first use, unless a
copy already exists locally in weights/. Exposes
predict(path) -> {"label": str, "confidence": float, "probabilities": dict, "model_version": str, "calibrated_confidence": float, "calibrated_probabilities": dict, "uncertainty_flag": str}.
"""

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from common.calibration import calibrate_single_prediction
from explainability.grad_cam import GradCAM, overlay_heatmap, to_base64_png
from modalities.ultrasound.model import build_model

WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"
MODEL_PATH = WEIGHTS_DIR / "ultrasound_model.pt"
METADATA_PATH = WEIGHTS_DIR / "ultrasound_metadata.json"

HF_REPO = "khalilurrahmanridoykhan/medical-imaging-ai-suite-weights"

_model = None
_metadata = None


def _ensure_weights() -> None:
    if MODEL_PATH.exists() and METADATA_PATH.exists():
        return
    from huggingface_hub import hf_hub_download

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_model = hf_hub_download(repo_id=HF_REPO, filename="ultrasound/ultrasound_model.pt")
    downloaded_meta = hf_hub_download(repo_id=HF_REPO, filename="ultrasound/metadata.json")
    Path(downloaded_model).replace(MODEL_PATH)
    Path(downloaded_meta).replace(METADATA_PATH)


def _load() -> None:
    global _model, _metadata
    if _model is not None:
        return
    _ensure_weights()
    _metadata = json.loads(METADATA_PATH.read_text())
    _model = build_model(num_classes=len(_metadata["classes"]), pretrained=False)
    _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    _model.eval()


def predict(input_path: str) -> dict:
    _load()
    size = _metadata["image_size"]
    tfm = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(_metadata["mean"], _metadata["std"]),
        ]
    )
    image = Image.open(input_path).convert("RGB")
    tensor = tfm(image).unsqueeze(0)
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


def _display_and_tensor(input_path: str):
    size = _metadata["image_size"]
    image = Image.open(input_path).convert("RGB")
    display_image = transforms.Compose(
        [transforms.Resize((size, size)), transforms.Grayscale(num_output_channels=3)]
    )(image)
    tensor = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(_metadata["mean"], _metadata["std"])]
    )(display_image).unsqueeze(0)
    return display_image, tensor


def explain(input_path: str, target_class: int | None = None) -> dict:
    """Grad-CAM over the last conv block (layer4). See
    explainability/grad_cam.py for the method and its limitations."""
    _load()
    display_image, tensor = _display_and_tensor(input_path)

    with GradCAM(_model, _model.layer4[-1]) as cam:
        result = cam(tensor, class_idx=target_class)
    overlay = overlay_heatmap(display_image, result["heatmap"])

    classes = _metadata["classes"]
    idx = result["class_idx"]
    return {
        "label": classes[idx],
        "confidence": float(result["probabilities"][idx]),
        "probabilities": dict(zip(classes, (float(p) for p in result["probabilities"]))),
        "model_version": _metadata.get("model_version", "1.0.0"),
        "method": "grad_cam",
        "target_class": classes[idx],
        "heatmap_overlay_png_base64": to_base64_png(overlay),
        "limitation": (
            "Grad-CAM shows which pixels most influenced this prediction; it is not a "
            "verified lesion location or a causal explanation of disease."
        ),
    }
