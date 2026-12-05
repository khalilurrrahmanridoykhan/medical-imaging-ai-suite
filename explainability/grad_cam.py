"""Grad-CAM for the ResNet18-based image classifiers (X-Ray, MRI,
Ultrasound). Not used for CT (3-D volume, no 2-D conv grid to hook the
same way) or ECG (1-D signal; see roadmap Phase 1 notes, which call for
occlusion/Integrated Gradients there instead of forcing Grad-CAM).

Grad-CAM shows which *region* of the input most moved the model's score
for one class. It is an approximate visualization of the model's own
attribution, not a verified lesion location or a causal explanation of
disease; always present it alongside that caveat.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
Networks via Gradient-Based Localization," ICCV 2017.
"""

import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_JET_STOPS = np.array([0.0, 0.35, 0.5, 0.65, 1.0])
_JET_COLORS = np.array(
    [
        [0, 0, 255],
        [0, 255, 255],
        [0, 255, 0],
        [255, 255, 0],
        [255, 0, 0],
    ]
)


class GradCAM:
    """Hooks one conv layer of `model` and computes a Grad-CAM heatmap for
    a chosen output class on a single input tensor."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self._activations = None
        self._gradients = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activations),
            target_layer.register_full_backward_hook(self._save_gradients),
        ]

    def remove(self) -> None:
        """Unregister this instance's hooks. Call after use (the infer.py
        callers use a try/finally) so repeated explain() calls on the
        same cached model don't accumulate hooks across requests."""
        for handle in self._handles:
            handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc_info) -> None:
        self.remove()

    def _save_activations(self, module, inp, out):
        self._activations = out.detach()

    def _save_gradients(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> dict:
        """input_tensor: (1, C, H, W), requires no pre-existing grad state.
        Returns {"heatmap": (H, W) float32 in [0, 1], "class_idx": int,
        "probabilities": (num_classes,) float32}."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        if class_idx is None:
            class_idx = int(probs.argmax())
        logits[0, class_idx].backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))  # (1, 1, h, w)
        cam = F.interpolate(
            cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        cam -= cam.min()
        peak = cam.max()
        if peak > 0:
            cam /= peak
        return {
            "heatmap": cam.detach().cpu().numpy().astype("float32"),
            "class_idx": class_idx,
            "probabilities": probs.detach().cpu().numpy().astype("float32"),
        }


def _colorize(heatmap: np.ndarray) -> np.ndarray:
    """Map a (H, W) float array in [0, 1] to an (H, W, 3) uint8 jet-style
    heatmap (blue = low attribution, red = high)."""
    r = np.interp(heatmap, _JET_STOPS, _JET_COLORS[:, 0])
    g = np.interp(heatmap, _JET_STOPS, _JET_COLORS[:, 1])
    b = np.interp(heatmap, _JET_STOPS, _JET_COLORS[:, 2])
    return np.stack([r, g, b], axis=-1).astype("uint8")


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.65) -> Image.Image:
    """Blend a Grad-CAM heatmap over `image`, with opacity scaled by each
    pixel's own attribution strength (not flat), so low-attribution areas
    stay close to the original image and only the attended region is
    strongly colorized."""
    base = np.asarray(image.convert("RGB"), dtype="float32")
    color = _colorize(heatmap).astype("float32")
    weight = (alpha * heatmap)[..., None]
    blended = (1 - weight) * base + weight * color
    return Image.fromarray(np.clip(blended, 0, 255).astype("uint8"))


def to_base64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
