"""Builds the structured evidence the chat LLM is grounded in (roadmap
Phase 4), instead of hand-typed performance prose that can silently drift
from the actual trained models.

Model performance numbers are read straight from each modality's own
metadata.json (written by train.py / scripts/calibration_report.py), the
same file scripts/baseline_report.py and scripts/calibration_report.py
already treat as the source of truth. Per-prediction and per-explanation
evidence comes from the dicts predict()/explain()/segment() already
return. The chat system prompt is then built only from these, so every
number the LLM can cite actually traces back to a real run.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DISCLAIMER = (
    "This is a learning/portfolio project. Nothing here is validated for "
    "clinical use, is a medical device, or should be used for real patient "
    "diagnosis or treatment decisions."
)

GROUNDING_INSTRUCTIONS = (
    "Ground every factual claim in the EVIDENCE block above, or in an attached image. "
    "If asked something the evidence does not cover - a clinical recommendation, a cause, "
    "a detail about a specific visual region without an attached image, or a statistic not "
    "listed - say plainly that you don't have that information rather than guessing or "
    "inventing a number. When you state a number, use exactly the value given in EVIDENCE."
)


def _metadata_path(modality: str) -> Path:
    weights_copy = ROOT / "weights" / f"{modality}_metadata.json"
    if weights_copy.exists():
        return weights_copy
    return ROOT / "modalities" / modality / "out" / "metadata.json"


def load_model_evidence(modality: str) -> dict:
    """Read a modality's own trained metadata.json: real test-set
    performance and calibration, not retyped by hand."""
    metadata = json.loads(_metadata_path(modality).read_text())
    return {
        "classes": metadata.get("classes", []),
        "test_accuracy": metadata.get("test_accuracy"),
        "test_auroc": metadata.get("test_auroc"),
        "accuracy_ci": metadata.get("accuracy_ci"),
        "per_class_metrics": metadata.get("per_class_metrics"),
        "calibration": metadata.get("calibration"),
    }


def format_model_evidence(modality: str, model_evidence: dict) -> str:
    lines = [f"Modality: {modality}", f"Classes: {', '.join(model_evidence['classes'])}"]

    acc = model_evidence.get("test_accuracy")
    ci = model_evidence.get("accuracy_ci")
    auroc = model_evidence.get("test_auroc")
    if acc is not None:
        ci_str = f" (95% CI {ci['low']:.3f}-{ci['high']:.3f}, n={ci['n']})" if ci else ""
        lines.append(f"Overall test accuracy: {acc:.3f}{ci_str}")
    if auroc is not None:
        lines.append(f"Test AUROC: {auroc:.3f}")

    per_class = model_evidence.get("per_class_metrics") or {}
    for cls, m in per_class.items():
        if cls == "macro":
            continue
        lines.append(
            f"  {cls}: precision={m['precision']:.3f}, recall={m['recall']:.3f}, "
            f"specificity={m['specificity']:.3f}, f1={m['f1']:.3f}, support={m['support']}"
        )

    cal = model_evidence.get("calibration")
    if cal:
        before = cal.get("test_metrics_before_calibration", {})
        after = cal.get("test_metrics_after_calibration", {})
        lines.append(
            f"Calibration: temperature={cal.get('temperature', 1.0):.3f}, "
            f"ECE before={before.get('ece', 0):.4f} -> after={after.get('ece', 0):.4f}, "
            f"review threshold (flags predictions below this calibrated confidence, set at "
            f"90% validation coverage)={cal.get('review_threshold', 0):.3f}"
        )
    return "\n".join(lines)


def format_prediction_evidence(prediction: dict) -> str:
    lines = [
        f"Predicted label: {prediction.get('label')}",
        f"Raw confidence: {prediction.get('confidence', 0):.4f}",
    ]
    calibrated = prediction.get("calibrated_confidence")
    if calibrated is not None:
        lines.append(f"Calibrated confidence: {calibrated:.4f}")
    flag = prediction.get("uncertainty_flag")
    if flag:
        lines.append(f"Uncertainty flag: {flag}")
    probs = prediction.get("probabilities") or prediction.get("calibrated_probabilities")
    if probs:
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        lines.append(
            "Full probability distribution: " + ", ".join(f"{cls}={p:.4f}" for cls, p in ranked)
        )
    return "\n".join(lines)


def format_explain_evidence(result: dict) -> str:
    lines = [
        "Visual explanation (Grad-CAM) was generated for this prediction.",
        f"Target class explained: {result.get('target_class')}",
    ]
    limitation = result.get("limitation")
    if limitation:
        lines.append(f"Limitation: {limitation}")
    lines.append(
        "A heatmap image highlighting which pixels most influenced the prediction was shown "
        "to the user, but it is not available to you as text - do not describe specific "
        "visual regions it covers unless the image itself is attached to this message."
    )
    return "\n".join(lines)


def format_localize_evidence(result: dict) -> str:
    lines = [
        "Lesion localization (U-Net segmentation) was generated for this prediction.",
        f"Predicted lesion area fraction of image: {result.get('lesion_area_fraction', 0):.4f}",
    ]
    gt = result.get("ground_truth_metrics")
    if gt:
        lines.append(
            "Ground-truth mask metrics (from the held-out test set, not this specific "
            "image): " + ", ".join(f"{k}={v:.3f}" for k, v in gt.items())
        )
    limitation = result.get("limitation")
    if limitation:
        lines.append(f"Limitation: {limitation}")
    return "\n".join(lines)


def build_evidence_block(
    modality: str,
    prediction: dict,
    model_evidence: dict,
    explain_result: dict | None = None,
    localize_result: dict | None = None,
) -> str:
    sections = [
        "EVIDENCE",
        "-- Historical model performance (real test-set results) --",
        format_model_evidence(modality, model_evidence),
        "-- This prediction --",
        format_prediction_evidence(prediction),
    ]
    if explain_result:
        sections += ["-- Visual explanation --", format_explain_evidence(explain_result)]
    if localize_result:
        sections += ["-- Lesion localization --", format_localize_evidence(localize_result)]
    return "\n".join(sections)
