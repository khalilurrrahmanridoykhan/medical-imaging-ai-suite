"""Integrated Gradients (Sundararajan, Taly & Yan, "Axiomatic Attribution
for Deep Networks," ICML 2017): a model-agnostic attribution method that
integrates the model's gradient along a straight-line path from a
zero baseline to the actual input. Used here for CT (3-D volume) and
ECG (1-D signal), where Grad-CAM's 2-D conv-grid hook
(explainability/grad_cam.py) doesn't apply - see that module's docstring
and docs/EXPLAINABILITY_NOTES.md for why those two were deliberately
excluded from Grad-CAM in Phase 1.

Like Grad-CAM, this is an approximate visualization of what moved the
model's own score for one class, not a verified lesion location or a
causal explanation of disease.
"""

import numpy as np
import torch
from PIL import Image, ImageDraw

from explainability.grad_cam import _colorize, overlay_heatmap, to_base64_png  # noqa: F401

__all__ = [
    "integrated_gradients",
    "render_volume_overlay",
    "render_waveform_overlay",
    "overlay_heatmap",
    "to_base64_png",
]


def integrated_gradients(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    steps: int = 50,
) -> dict:
    """input_tensor: (1, ...) any trailing shape, zero baseline. Returns
    {"attributions": input_tensor's shape minus the batch dim (numpy),
    "target_class": int, "probabilities": (num_classes,) float32}."""
    model.eval()
    baseline = torch.zeros_like(input_tensor)

    with torch.no_grad():
        probabilities = torch.softmax(model(input_tensor)[0], dim=0)
    if target_class is None:
        target_class = int(probabilities.argmax())

    grads = []
    for step in range(steps + 1):
        alpha = step / steps
        scaled_input = (
            (baseline + alpha * (input_tensor - baseline)).clone().detach().requires_grad_(True)
        )
        output = model(scaled_input)
        prob = torch.softmax(output, dim=1)[0, target_class]
        (grad,) = torch.autograd.grad(prob, scaled_input)
        grads.append(grad.detach())

    avg_grad = torch.stack(grads).mean(dim=0)
    attributions = ((input_tensor - baseline) * avg_grad)[0]

    return {
        "attributions": attributions.cpu().numpy().astype("float32"),
        "target_class": target_class,
        "probabilities": probabilities.detach().cpu().numpy().astype("float32"),
    }


def render_volume_overlay(volume: np.ndarray, attribution: np.ndarray, upscale: int = 8) -> Image.Image:
    """volume, attribution: (D, H, W) (channel dim already dropped).
    Max-intensity-projects both along depth, upsamples for visibility,
    and overlays attribution magnitude onto the raw-volume projection."""
    display_proj = volume.max(axis=0)
    display_proj = display_proj / (display_proj.max() or 1.0)
    display_img = Image.fromarray((display_proj * 255).astype("uint8")).convert("RGB")

    magnitude = np.abs(attribution).max(axis=0)
    magnitude = magnitude / (magnitude.max() or 1.0)

    size = (display_img.width * upscale, display_img.height * upscale)
    display_img = display_img.resize(size, Image.NEAREST)
    magnitude_img = Image.fromarray((magnitude * 255).astype("uint8")).resize(size, Image.BILINEAR)
    magnitude_resized = np.asarray(magnitude_img, dtype="float32") / 255.0

    return overlay_heatmap(display_img, magnitude_resized)


def render_waveform_overlay(
    signal: np.ndarray, attribution: np.ndarray, width: int = 748, height: int = 160
) -> Image.Image:
    """signal, attribution: (N,) 1-D arrays. Renders a colored strip of
    attribution magnitude (same jet colormap as Grad-CAM) with the raw
    waveform drawn on top as a white line."""
    n = len(signal)
    magnitude = np.abs(attribution)
    magnitude = magnitude / (magnitude.max() or 1.0)
    heatmap_strip = np.tile(magnitude[None, :], (height, 1))
    color = _colorize(heatmap_strip)
    img = Image.fromarray(color).resize((width, height), Image.BILINEAR)

    draw = ImageDraw.Draw(img)
    span = signal.max() - signal.min()
    normalized = (signal - signal.min()) / (span or 1.0)
    xs = np.linspace(0, width - 1, n)
    ys = (height - 1) - normalized * (height - 1)
    draw.line(list(zip(xs.tolist(), ys.tolist())), fill=(255, 255, 255), width=2)
    return img
