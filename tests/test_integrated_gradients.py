import numpy as np
import torch
import torch.nn as nn

from explainability.integrated_gradients import (
    integrated_gradients,
    render_volume_overlay,
    render_waveform_overlay,
)


class _Tiny3DModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 2, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool3d(1)

    def forward(self, x):
        return self.pool(self.conv(x)).flatten(1)


class _Tiny1DModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 2, kernel_size=5, padding=2)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        return self.pool(self.conv(x)).flatten(1)


def test_integrated_gradients_matches_input_shape_for_3d_model():
    model = _Tiny3DModel().eval()
    tensor = torch.rand(1, 1, 28, 28, 28)

    result = integrated_gradients(model, tensor, steps=8)

    assert result["attributions"].shape == (1, 28, 28, 28)
    assert result["target_class"] in (0, 1)
    assert result["probabilities"].shape == (2,)
    assert abs(result["probabilities"].sum() - 1.0) < 1e-4


def test_integrated_gradients_matches_input_shape_for_1d_model():
    model = _Tiny1DModel().eval()
    tensor = torch.rand(1, 1, 187)

    result = integrated_gradients(model, tensor, steps=8)

    assert result["attributions"].shape == (1, 187)


def test_integrated_gradients_respects_explicit_target_class():
    model = _Tiny1DModel().eval()
    tensor = torch.rand(1, 1, 187)

    result = integrated_gradients(model, tensor, target_class=0, steps=4)

    assert result["target_class"] == 0


def test_render_volume_overlay_returns_upscaled_rgb_image():
    volume = np.random.rand(28, 28, 28).astype("float32")
    attribution = np.random.rand(28, 28, 28).astype("float32")

    image = render_volume_overlay(volume, attribution, upscale=4)

    assert image.mode == "RGB"
    assert image.size == (28 * 4, 28 * 4)


def test_render_waveform_overlay_returns_requested_size():
    signal = np.sin(np.linspace(0, 10, 187)).astype("float32")
    attribution = np.random.rand(187).astype("float32")

    image = render_waveform_overlay(signal, attribution, width=200, height=50)

    assert image.size == (200, 50)
