from PIL import Image

from modalities.xray import infer
from modalities.xray.model import build_model


def test_predict_contract(tmp_path, monkeypatch):
    # Inject a random-weight model and fake metadata instead of downloading
    # real trained weights from Hugging Face Hub.
    monkeypatch.setattr(infer, "_load", lambda: None)
    infer._model = build_model(num_classes=2, pretrained=False)
    infer._model.eval()
    infer._metadata = {
        "classes": ["NORMAL", "PNEUMONIA"],
        "image_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }

    image_path = tmp_path / "sample.png"
    Image.new("L", (64, 64), color=128).save(image_path)

    result = infer.predict(str(image_path))

    assert set(result) == {
        "label",
        "confidence",
        "probabilities",
        "model_version",
        "calibrated_confidence",
        "calibrated_probabilities",
        "uncertainty_flag",
    }
    assert result["label"] in infer._metadata["classes"]
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"]) == set(infer._metadata["classes"])
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
    assert result["model_version"] == "1.0.0"  # falls back when metadata omits it
    # No "calibration" key in this fake metadata -> temperature=1.0 no-op.
    assert result["calibrated_confidence"] == result["confidence"]
    assert result["uncertainty_flag"] == "ok"  # review_threshold defaults to 0.0, never flags


def test_explain_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, "_load", lambda: None)
    infer._model = build_model(num_classes=2, pretrained=False)
    infer._model.eval()
    infer._metadata = {
        "classes": ["NORMAL", "PNEUMONIA"],
        "image_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }

    image_path = tmp_path / "sample.png"
    Image.new("L", (64, 64), color=128).save(image_path)

    result = infer.explain(str(image_path))

    assert result["method"] == "grad_cam"
    assert result["target_class"] == result["label"]
    assert "limitation" in result
    assert len(result["heatmap_overlay_png_base64"]) > 100
