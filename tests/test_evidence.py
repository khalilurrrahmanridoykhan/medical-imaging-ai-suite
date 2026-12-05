import json

from common.evidence import (
    build_evidence_block,
    format_explain_evidence,
    format_localize_evidence,
    format_model_evidence,
    format_prediction_evidence,
    load_model_evidence,
)


def test_load_model_evidence_reads_real_metadata():
    evidence = load_model_evidence("xray")
    assert evidence["classes"] == ["NORMAL", "PNEUMONIA"]
    assert 0.0 < evidence["test_accuracy"] < 1.0
    assert "NORMAL" in evidence["per_class_metrics"]
    assert evidence["calibration"]["temperature"] > 0


def test_load_model_evidence_falls_back_to_training_out_dir(monkeypatch, tmp_path):
    out_dir = tmp_path / "modalities" / "fake" / "out"
    out_dir.mkdir(parents=True)
    (out_dir / "metadata.json").write_text(json.dumps({"classes": ["A", "B"], "test_accuracy": 0.5}))

    monkeypatch.setattr("common.evidence.ROOT", tmp_path)
    evidence = load_model_evidence("fake")

    assert evidence["classes"] == ["A", "B"]
    assert evidence["test_accuracy"] == 0.5
    assert evidence["calibration"] is None


def test_format_model_evidence_includes_real_numbers():
    evidence = load_model_evidence("xray")
    text = format_model_evidence("xray", evidence)

    assert "xray" in text
    assert "NORMAL" in text
    assert "Calibration" in text


def test_format_prediction_evidence_includes_probabilities():
    prediction = {
        "label": "PNEUMONIA",
        "confidence": 0.93,
        "calibrated_confidence": 0.9,
        "uncertainty_flag": "ok",
        "probabilities": {"NORMAL": 0.07, "PNEUMONIA": 0.93},
    }
    text = format_prediction_evidence(prediction)

    assert "PNEUMONIA" in text
    assert "0.9300" in text
    assert "NORMAL=0.0700" in text


def test_format_explain_evidence_mentions_limitation():
    result = {"target_class": "PNEUMONIA", "limitation": "Grad-CAM shows correlation, not causation."}
    text = format_explain_evidence(result)

    assert "PNEUMONIA" in text
    assert "correlation" in text


def test_format_localize_evidence_includes_ground_truth_when_present():
    result = {
        "lesion_area_fraction": 0.12,
        "ground_truth_metrics": {"dice": 0.72, "iou": 0.6},
        "limitation": "U-Net baseline, not clinically validated.",
    }
    text = format_localize_evidence(result)

    assert "0.1200" in text
    assert "dice=0.720" in text


def test_build_evidence_block_combines_all_sections():
    model_evidence = load_model_evidence("xray")
    prediction = {
        "label": "NORMAL",
        "confidence": 0.8,
        "probabilities": {"NORMAL": 0.8, "PNEUMONIA": 0.2},
    }

    block = build_evidence_block("xray", prediction, model_evidence)
    assert "EVIDENCE" in block
    assert "Historical model performance" in block
    assert "This prediction" in block
    assert "Visual explanation" not in block

    block_with_explain = build_evidence_block(
        "xray",
        prediction,
        model_evidence,
        explain_result={"target_class": "NORMAL", "limitation": "x"},
        localize_result={"lesion_area_fraction": 0.1},
    )
    assert "Visual explanation" in block_with_explain
    assert "Lesion localization" in block_with_explain
