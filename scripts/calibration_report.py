"""Phase 3 calibration/uncertainty reporting: fit temperature scaling on
each model's validation split, score ECE/Brier/NLL on test before and
after, compute a coverage-risk (selective prediction) curve, and pick a
"review needed" confidence threshold from validation data.

Reuses each modality's own train.py split logic and model builder (no
retraining) against the already-trained weights in weights/. Writes
results into each weights/<name>_metadata.json under "calibration", and
renders docs/CALIBRATION_REPORT.md.

Usage:
    python -m scripts.calibration_report
"""

import json
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from common.calibration import (
    brier_score,
    coverage_risk_curve,
    collect_logits,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    review_threshold_for_coverage,
    softmax_probs,
)
from common.device import get_device

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"
DEVICE = get_device()


def _collect_xray():
    from modalities.xray.data import CLASSES, download
    from modalities.xray.model import build_model
    from modalities.xray.train import ImagePathDataset, build_transforms

    image_root = download()
    train_folder = ImageFolder(image_root / "train")
    val_folder = ImageFolder(image_root / "val")
    combined_samples = train_folder.samples + val_folder.samples
    combined_targets = train_folder.targets + val_folder.targets
    _, val_idx = train_test_split(
        range(len(combined_samples)), test_size=0.1, stratify=combined_targets, random_state=42
    )
    val_samples = [combined_samples[i] for i in val_idx]

    val_ds = ImagePathDataset(val_samples, build_transforms(train=False))
    test_ds = ImageFolder(image_root / "test", transform=build_transforms(train=False))

    model = build_model(num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS_DIR / "xray_model.pt", map_location="cpu"))
    return model.to(DEVICE), val_ds, test_ds, CLASSES


def _collect_mri():
    from modalities.mri.data import CLASSES, download
    from modalities.mri.model import build_model
    from modalities.mri.train import ImagePathDataset, build_transforms

    data_root = download()
    training_folder = ImageFolder(data_root / "Training")
    _, val_idx = train_test_split(
        range(len(training_folder.samples)),
        test_size=0.1,
        stratify=training_folder.targets,
        random_state=42,
    )
    val_samples = [training_folder.samples[i] for i in val_idx]

    val_ds = ImagePathDataset(val_samples, build_transforms(train=False))
    test_ds = ImageFolder(data_root / "Testing", transform=build_transforms(train=False))

    model = build_model(num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS_DIR / "mri_model.pt", map_location="cpu"))
    return model.to(DEVICE), val_ds, test_ds, CLASSES


def _collect_ultrasound():
    from modalities.ultrasound.data import CLASSES, download, list_samples
    from modalities.ultrasound.model import build_model
    from modalities.ultrasound.train import ImagePathDataset, build_transforms

    image_root = download()
    samples = list_samples(image_root)
    targets = [label for _, label in samples]
    _, temp_samples, _, temp_targets = train_test_split(
        samples, targets, test_size=0.2, stratify=targets, random_state=42
    )
    val_samples, test_samples = train_test_split(
        temp_samples, test_size=0.5, stratify=temp_targets, random_state=42
    )

    val_ds = ImagePathDataset(val_samples, build_transforms(train=False))
    test_ds = ImagePathDataset(test_samples, build_transforms(train=False))

    model = build_model(num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS_DIR / "ultrasound_model.pt", map_location="cpu"))
    return model.to(DEVICE), val_ds, test_ds, CLASSES


def _collect_ct():
    from modalities.ct.data import CLASSES, load_splits
    from modalities.ct.model import build_model
    from modalities.ct.train import NormalizedVolumes

    _, val_base, test_base = load_splits()
    val_ds = NormalizedVolumes(val_base)
    test_ds = NormalizedVolumes(test_base)

    model = build_model(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(WEIGHTS_DIR / "ct_model.pt", map_location="cpu"))
    return model.to(DEVICE), val_ds, test_ds, CLASSES


def _collect_ecg():
    from modalities.ecg.data import CLASSES, download, load_split
    from modalities.ecg.model import build_model
    from modalities.ecg.train import SignalDataset

    data_dir = download()
    train_signals, train_labels = load_split(data_dir, "train")
    test_signals, test_labels = load_split(data_dir, "test")
    _, val_idx = train_test_split(
        range(len(train_signals)), test_size=0.1, stratify=train_labels, random_state=42
    )

    val_ds = SignalDataset(train_signals[val_idx], train_labels[val_idx])
    test_ds = SignalDataset(test_signals, test_labels)

    model = build_model(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(WEIGHTS_DIR / "ecg_model.pt", map_location="cpu"))
    return model.to(DEVICE), val_ds, test_ds, CLASSES


COLLECTORS = {
    "xray": _collect_xray,
    "ct": _collect_ct,
    "mri": _collect_mri,
    "ultrasound": _collect_ultrasound,
    "ecg": _collect_ecg,
}

# Flagged in the reliability roadmap as classes whose calibration is
# worth checking individually, since they're this suite's known weak
# spots (see README's per-model notes).
FLAGGED_CLASSES = {
    "xray": "NORMAL",
    "ct": "malignant",
    "mri": "glioma",
}


def per_class_confidence_accuracy(probs, labels, classes, class_name) -> dict:
    idx = classes.index(class_name)
    predictions = probs.argmax(axis=1)
    mask = labels.numpy() == idx if hasattr(labels, "numpy") else labels == idx
    if mask.sum() == 0:
        return {"n": 0}
    return {
        "n": int(mask.sum()),
        "mean_confidence": float(probs[mask].max(axis=1).mean()),
        "accuracy": float((predictions[mask] == idx).mean()),
    }


def run_modality(name: str) -> dict:
    model, val_ds, test_ds, classes = COLLECTORS[name]()
    batch_size = 256 if name == "ecg" else 16
    val_logits, val_labels = collect_logits(model, DataLoader(val_ds, batch_size=batch_size), DEVICE)
    test_logits, test_labels = collect_logits(model, DataLoader(test_ds, batch_size=batch_size), DEVICE)

    temperature = fit_temperature(val_logits, val_labels)

    val_labels_np, test_labels_np = val_labels.numpy(), test_labels.numpy()
    uncal_test_probs = softmax_probs(test_logits, 1.0)
    cal_test_probs = softmax_probs(test_logits, temperature)
    cal_val_probs = softmax_probs(val_logits, temperature)

    before = {
        "ece": expected_calibration_error(uncal_test_probs, test_labels_np)["ece"],
        "brier": brier_score(uncal_test_probs, test_labels_np),
        "nll": negative_log_likelihood(uncal_test_probs, test_labels_np),
    }
    after = {
        "ece": expected_calibration_error(cal_test_probs, test_labels_np)["ece"],
        "brier": brier_score(cal_test_probs, test_labels_np),
        "nll": negative_log_likelihood(cal_test_probs, test_labels_np),
    }
    reliability_bins = expected_calibration_error(cal_test_probs, test_labels_np)["bins"]
    coverage_risk = coverage_risk_curve(cal_test_probs, test_labels_np)
    review_threshold = review_threshold_for_coverage(cal_val_probs, val_labels_np, target_coverage=0.9)

    result = {
        "temperature": temperature,
        "review_threshold": review_threshold,
        "review_threshold_coverage": 0.9,
        "test_metrics_before_calibration": before,
        "test_metrics_after_calibration": after,
        "reliability_diagram_bins": reliability_bins,
        "coverage_risk_curve": coverage_risk,
    }
    if name in FLAGGED_CLASSES:
        result["flagged_class_check"] = {
            "class": FLAGGED_CLASSES[name],
            "before": per_class_confidence_accuracy(uncal_test_probs, test_labels_np, classes, FLAGGED_CLASSES[name]),
            "after": per_class_confidence_accuracy(cal_test_probs, test_labels_np, classes, FLAGGED_CLASSES[name]),
        }
    return result


def render_markdown(all_results: dict) -> str:
    lines = [
        "# Calibration & Uncertainty Report (Phase 3)",
        "",
        "Generated by `python -m scripts.calibration_report`. Temperature is fit on each",
        "model's validation split (never on test); all metrics below are on the held-out",
        "test split. `calibrated_confidence` and `uncertainty_flag` in `predict()`'s output",
        "use the temperature and review_threshold recorded here.",
        "",
        "## Before vs. after temperature scaling (test set)",
        "",
        "| Model | T | ECE before | ECE after | Brier before | Brier after | NLL before | NLL after |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in all_results.items():
        b, a = r["test_metrics_before_calibration"], r["test_metrics_after_calibration"]
        lines.append(
            f"| {name} | {r['temperature']:.3f} | {b['ece']:.4f} | {a['ece']:.4f} | "
            f"{b['brier']:.4f} | {a['brier']:.4f} | {b['nll']:.4f} | {a['nll']:.4f} |"
        )
    lines += [
        "",
        "ECE/Brier/NLL all go down (better) after calibration for a model that was",
        "overconfident relative to its real accuracy; T > 1 means temperature scaling",
        "softened (cooled) that overconfidence.",
        "",
        "## Coverage-risk (selective prediction) curves",
        "",
        "If only the most-confident X% of test predictions were accepted and the rest",
        "flagged for manual review, this is the error rate (\"risk\") among the accepted ones:",
        "",
    ]
    for name, r in all_results.items():
        lines.append(f"**{name}** (review_threshold for 90% coverage: {r['review_threshold']:.3f})")
        lines.append("")
        lines.append("| Coverage | Risk (error rate) | Confidence threshold | n |")
        lines.append("|---|---|---|---|")
        for point in r["coverage_risk_curve"]:
            lines.append(
                f"| {point['coverage']:.0%} | {point['risk']:.4f} | "
                f"{point['confidence_threshold']:.3f} | {point['n']} |"
            )
        lines.append("")
    lines += ["## Flagged class checks", ""]
    for name, r in all_results.items():
        if "flagged_class_check" not in r:
            continue
        fc = r["flagged_class_check"]
        lines.append(f"**{name} / {fc['class']}** (n={fc['before']['n']}):")
        lines.append(
            f"- Before: mean confidence {fc['before']['mean_confidence']:.3f}, "
            f"accuracy {fc['before']['accuracy']:.3f} "
            f"(gap {fc['before']['mean_confidence'] - fc['before']['accuracy']:+.3f})"
        )
        lines.append(
            f"- After: mean confidence {fc['after']['mean_confidence']:.3f}, "
            f"accuracy {fc['after']['accuracy']:.3f} "
            f"(gap {fc['after']['mean_confidence'] - fc['after']['accuracy']:+.3f})"
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    all_results = {}
    for name in COLLECTORS:
        print(f"Calibrating {name}...")
        result = run_modality(name)
        all_results[name] = result

        metadata_path = WEIGHTS_DIR / f"{name}_metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["calibration"] = {
            "temperature": result["temperature"],
            "review_threshold": result["review_threshold"],
            "review_threshold_coverage": result["review_threshold_coverage"],
            "test_metrics_before_calibration": result["test_metrics_before_calibration"],
            "test_metrics_after_calibration": result["test_metrics_after_calibration"],
        }
        metadata_path.write_text(json.dumps(metadata, indent=2))

    report = render_markdown(all_results)
    out_path = ROOT / "docs" / "CALIBRATION_REPORT.md"
    out_path.write_text(report)
    print(f"Wrote {out_path}")
    print(f"Updated calibration fields in {', '.join(f'{n}_metadata.json' for n in COLLECTORS)}")


if __name__ == "__main__":
    main()
