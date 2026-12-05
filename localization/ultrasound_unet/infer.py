"""Inference for the BUSI ultrasound lesion-segmentation U-Net.

Loads weights trained by train.py (no Hugging Face Hub upload yet,
unlike the five classifiers; this is a local baseline artifact for now).
Exposes segment(path) -> {"mask_overlay_png_base64", ...}, and
optionally scores against a ground-truth mask file when one is given.
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common.metrics import segmentation_metrics
from localization.ultrasound_unet.data import load_union_mask
from localization.ultrasound_unet.model import build_model

OUT_DIR = Path(__file__).resolve().parent / "out"
MODEL_PATH = OUT_DIR / "ultrasound_unet_model.pt"
METADATA_PATH = OUT_DIR / "metadata.json"

_model = None
_metadata = None


def _load() -> None:
    global _model, _metadata
    if _model is not None:
        return
    if not (MODEL_PATH.exists() and METADATA_PATH.exists()):
        raise FileNotFoundError(
            f"No trained weights at {MODEL_PATH}. Run "
            "`python -m localization.ultrasound_unet.train` first."
        )
    _metadata = json.loads(METADATA_PATH.read_text())
    _model = build_model()
    _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    _model.eval()


def _overlay_mask(image: Image.Image, mask: np.ndarray, color=(255, 60, 60), alpha=0.45) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype="float32")
    color_layer = np.array(color, dtype="float32")
    weight = (alpha * mask.astype("float32"))[..., None]
    blended = (1 - weight) * base + weight * color_layer
    return Image.fromarray(np.clip(blended, 0, 255).astype("uint8"))


def _to_base64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def segment(input_path: str, ground_truth_mask_paths: list | None = None) -> dict:
    _load()
    size = _metadata["image_size"]
    display_image = Image.open(input_path).convert("L").resize((size, size), Image.BILINEAR)
    tensor = torch.from_numpy(np.array(display_image, dtype="float32") / 255.0)
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        probs = torch.sigmoid(_model(tensor))[0, 0]
    pred_mask = (probs > 0.5).numpy()
    overlay = _overlay_mask(display_image, pred_mask)

    result = {
        "method": "unet",
        "model_version": _metadata.get("model_version", "1.0.0"),
        "lesion_area_fraction": float(pred_mask.mean()),
        "mask_overlay_png_base64": _to_base64_png(overlay),
        "limitation": (
            "A predicted lesion mask from a small U-Net baseline, not a radiologist-verified "
            "segmentation. Dice/IoU are only reported against this dataset's own annotations."
        ),
    }
    if ground_truth_mask_paths:
        true_mask = np.array(
            load_union_mask(ground_truth_mask_paths).resize((size, size), Image.NEAREST)
        ) > 0
        result["ground_truth_metrics"] = segmentation_metrics(pred_mask, true_mask)
    return result
