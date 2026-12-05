import base64
import io

import torch
from PIL import Image
from torchvision.models import resnet18

from explainability.grad_cam import GradCAM, overlay_heatmap, to_base64_png


def _tiny_model():
    model = resnet18(weights=None, num_classes=2)
    model.eval()
    return model


def test_grad_cam_heatmap_shape_and_range():
    model = _tiny_model()
    tensor = torch.rand(1, 3, 224, 224)

    with GradCAM(model, model.layer4[-1]) as cam:
        result = cam(tensor)

    heatmap = result["heatmap"]
    assert heatmap.shape == (224, 224)
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0 + 1e-6
    assert result["class_idx"] in (0, 1)
    assert result["probabilities"].shape == (2,)


def test_grad_cam_respects_explicit_class_idx():
    model = _tiny_model()
    tensor = torch.rand(1, 3, 224, 224)

    with GradCAM(model, model.layer4[-1]) as cam:
        result = cam(tensor, class_idx=1)

    assert result["class_idx"] == 1


def test_grad_cam_removes_hooks_on_exit():
    model = _tiny_model()
    tensor = torch.rand(1, 3, 224, 224)

    with GradCAM(model, model.layer4[-1]) as cam:
        cam(tensor)
    assert len(model.layer4[-1]._forward_hooks) == 0
    assert len(model.layer4[-1]._backward_hooks) == 0

    # A second, independent GradCAM instance should work cleanly afterward,
    # proving the first instance's hooks didn't linger.
    with GradCAM(model, model.layer4[-1]) as cam2:
        result = cam2(tensor)
    assert result["heatmap"].shape == (224, 224)


def test_overlay_heatmap_preserves_size_and_mode():
    image = Image.new("RGB", (224, 224), color=(100, 100, 100))
    heatmap = torch.rand(224, 224).numpy()

    overlay = overlay_heatmap(image, heatmap)

    assert overlay.size == (224, 224)
    assert overlay.mode == "RGB"


def test_to_base64_png_roundtrips_to_a_valid_png():
    image = Image.new("RGB", (16, 16), color=(10, 20, 30))

    encoded = to_base64_png(image)
    decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))

    assert decoded.format == "PNG"
    assert decoded.size == (16, 16)
