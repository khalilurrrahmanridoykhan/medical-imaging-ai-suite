"""Phase 5 case report: one shareable document bundling a prediction
with the real evidence behind it - Phase 0 model performance, Phase 1
Grad-CAM, Phase 2 segmentation, Phase 3 calibration/uncertainty - using
the same formatting functions Phase 4 grounds the chat LLM in, so the
report and the chat never tell two different stories about one result.
"""

from datetime import datetime, timezone

from common.evidence import (
    DISCLAIMER,
    format_explain_evidence,
    format_localize_evidence,
    format_model_evidence,
    format_prediction_evidence,
)


def build_case_report(
    modality: str,
    prediction: dict,
    model_evidence: dict,
    explain_result: dict | None = None,
    localize_result: dict | None = None,
    explain_image_b64: str | None = None,
    localize_image_b64: str | None = None,
    audit_id: str | None = None,
) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "modality": modality,
        "audit_id": audit_id,
        "disclaimer": DISCLAIMER,
        "prediction": prediction,
        "model_evidence": model_evidence,
        "explain_result": explain_result,
        "localize_result": localize_result,
        "explain_image_b64": explain_image_b64,
        "localize_image_b64": localize_image_b64,
    }


def render_case_report_markdown(report: dict) -> str:
    lines = [f"# {report['modality']} case report", "", f"Generated: {report['generated_at']}"]
    if report.get("audit_id"):
        lines.append(f"Audit log reference: `{report['audit_id']}`")
    lines += ["", f"> {report['disclaimer']}", ""]

    lines += [
        "## This prediction",
        "",
        "```",
        format_prediction_evidence(report["prediction"]),
        "```",
        "",
        "## Model performance (real test-set results)",
        "",
        "```",
        format_model_evidence(report["modality"], report["model_evidence"]),
        "```",
        "",
    ]

    if report.get("explain_result"):
        lines += [
            "## Visual explanation (Grad-CAM)",
            "",
            "```",
            format_explain_evidence(report["explain_result"]),
            "```",
            "",
        ]
        if report.get("explain_image_b64"):
            lines += [
                f"![Grad-CAM heatmap overlay](data:image/png;base64,{report['explain_image_b64']})",
                "",
            ]

    if report.get("localize_result"):
        lines += [
            "## Lesion localization (U-Net)",
            "",
            "```",
            format_localize_evidence(report["localize_result"]),
            "```",
            "",
        ]
        if report.get("localize_image_b64"):
            lines += [
                f"![Predicted lesion mask overlay](data:image/png;base64,{report['localize_image_b64']})",
                "",
            ]

    return "\n".join(lines) + "\n"
