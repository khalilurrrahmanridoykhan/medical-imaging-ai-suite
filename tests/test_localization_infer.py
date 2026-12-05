from PIL import Image

from localization.ultrasound_unet import infer
from localization.ultrasound_unet.model import build_model


def test_segment_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, "_load", lambda: None)
    infer._model = build_model(base_channels=4)
    infer._model.eval()
    infer._metadata = {"image_size": 64, "model_version": "1.0.0"}

    image_path = tmp_path / "sample.png"
    Image.new("L", (100, 120), color=128).save(image_path)

    result = infer.segment(str(image_path))

    assert result["method"] == "unet"
    assert 0.0 <= result["lesion_area_fraction"] <= 1.0
    assert "limitation" in result
    assert "ground_truth_metrics" not in result
    assert len(result["mask_overlay_png_base64"]) > 100


def test_segment_scores_against_ground_truth_when_given(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, "_load", lambda: None)
    infer._model = build_model(base_channels=4)
    infer._model.eval()
    infer._metadata = {"image_size": 64, "model_version": "1.0.0"}

    image_path = tmp_path / "sample.png"
    Image.new("L", (64, 64), color=128).save(image_path)
    mask_path = tmp_path / "sample_mask.png"
    Image.new("L", (64, 64), color=0).save(mask_path)

    result = infer.segment(str(image_path), ground_truth_mask_paths=[mask_path])

    assert "ground_truth_metrics" in result
    assert set(result["ground_truth_metrics"]) == {"dice", "iou", "sensitivity", "specificity"}
