from common.evidence import load_model_evidence
from common.report import build_case_report, render_case_report_markdown


def test_build_case_report_combines_pieces():
    model_evidence = load_model_evidence("xray")
    prediction = {
        "label": "PNEUMONIA",
        "confidence": 0.9,
        "probabilities": {"NORMAL": 0.1, "PNEUMONIA": 0.9},
    }

    report = build_case_report("xray", prediction, model_evidence, audit_id="abc123")

    assert report["modality"] == "xray"
    assert report["audit_id"] == "abc123"
    assert report["prediction"] == prediction
    assert "generated_at" in report
    assert "portfolio project" in report["disclaimer"]


def test_render_case_report_markdown_includes_core_sections():
    model_evidence = load_model_evidence("xray")
    prediction = {
        "label": "PNEUMONIA",
        "confidence": 0.9,
        "probabilities": {"NORMAL": 0.1, "PNEUMONIA": 0.9},
    }
    report = build_case_report("xray", prediction, model_evidence)

    markdown = render_case_report_markdown(report)

    assert "# xray case report" in markdown
    assert "This prediction" in markdown
    assert "Model performance" in markdown
    assert "PNEUMONIA" in markdown
    assert "Visual explanation" not in markdown
    assert "Lesion localization" not in markdown


def test_render_case_report_markdown_includes_explain_and_localize_when_present():
    model_evidence = load_model_evidence("xray")
    prediction = {"label": "PNEUMONIA", "confidence": 0.9}
    report = build_case_report(
        "xray",
        prediction,
        model_evidence,
        explain_result={"target_class": "PNEUMONIA", "limitation": "x"},
        localize_result={"lesion_area_fraction": 0.1},
        explain_image_b64="AAA",
        localize_image_b64="BBB",
        audit_id="abc123",
    )

    markdown = render_case_report_markdown(report)

    assert "Visual explanation" in markdown
    assert "data:image/png;base64,AAA" in markdown
    assert "Lesion localization" in markdown
    assert "data:image/png;base64,BBB" in markdown
    assert "abc123" in markdown
