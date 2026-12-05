"""Phase 5 model cards: one per modality, auto-generated from each
model's real metadata.json (test accuracy/AUROC/per-class metrics,
calibration) rather than hand-written, so they can't drift from the
actual trained model the way free-text documentation can.

Cross-references the qualitative findings already written up in
docs/EXPLAINABILITY_NOTES.md, docs/LOCALIZATION_NOTES.md, and
docs/CALIBRATION_REPORT.md rather than restating them.

Usage:
    python -m scripts.model_cards
"""

from pathlib import Path

from common.evidence import format_model_evidence, load_model_evidence

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "model_cards"

INTENDED_USE = (
    "Research and portfolio demonstration only. Not validated for clinical use, not a "
    "medical device, and not a substitute for a qualified clinician's judgment. No "
    "external clinical validation has been performed."
)

DATASETS = {
    "xray": "Chest X-Ray Images (Pneumonia) - Kaggle (paultimothymooney/chest-xray-pneumonia).",
    "ct": "NoduleMNIST3D (MedMNIST v2) - pre-cropped 28x28x28 lung-nodule patches, not whole scans.",
    "mri": "Brain Tumor MRI Dataset - Kaggle (masoudnickparvar/brain-tumor-mri-dataset).",
    "ultrasound": "Dataset of Breast Ultrasound Images (BUSI) - Al-Dhabyani et al., Data in Brief 2020.",
    "ecg": "MIT-BIH Arrhythmia Database, pre-segmented 187-sample heartbeats (Kachuee preprocessing).",
}

ARCHITECTURE = {
    "xray": "ResNet18 (ImageNet-pretrained, fine-tuned), 2D RGB input.",
    "ct": "3D CNN over a 28x28x28 voxel patch.",
    "mri": "ResNet18 (ImageNet-pretrained, fine-tuned), 2D RGB input.",
    "ultrasound": "ResNet18 (ImageNet-pretrained, fine-tuned), 2D RGB input.",
    "ecg": "1D CNN over a 187-sample waveform.",
}

EXPLAINABILITY_REF = {
    "xray": "Grad-CAM (see docs/EXPLAINABILITY_NOTES.md) - heatmaps landed on non-lung regions "
    "in both real samples reviewed; a documented, unresolved limitation of this model, "
    "not of Grad-CAM in general.",
    "mri": "Grad-CAM (see docs/EXPLAINABILITY_NOTES.md) - localized well onto the real tumor "
    "region on reviewed samples, including a misclassified glioma case.",
    "ultrasound": "Grad-CAM (see docs/EXPLAINABILITY_NOTES.md) - localized well onto real lesions "
    "on reviewed samples.",
    "ct": "No Grad-CAM: a 3-D volume needs 3-D/slice-wise attribution instead of the 2-D hook "
    "used here; not implemented in this project.",
    "ecg": "No Grad-CAM: a 1-D signal needs Integrated Gradients/occlusion sensitivity instead "
    "of the 2-D hook used here; not implemented in this project.",
}

LOCALIZATION_REF = {
    "ultrasound": "U-Net lesion segmentation (see docs/LOCALIZATION_NOTES.md) - test Dice 0.722, "
    "IoU 0.632; on one reviewed benign sample it found the real lesion but also "
    "hallucinated a second, spurious region.",
}


def render_model_card(modality: str) -> str:
    evidence = load_model_evidence(modality)
    lines = [
        f"# Model Card - {modality}",
        "",
        "## Intended use",
        "",
        INTENDED_USE,
        "",
        "## Training data",
        "",
        DATASETS.get(modality, "Not documented."),
        "",
        "## Architecture",
        "",
        ARCHITECTURE.get(modality, "Not documented."),
        "",
        "## Performance (real test-set results)",
        "",
        "```",
        format_model_evidence(modality, evidence),
        "```",
        "",
        "## Explainability",
        "",
        EXPLAINABILITY_REF.get(modality, "Not available for this modality."),
        "",
    ]
    if modality in LOCALIZATION_REF:
        lines += ["## Localization", "", LOCALIZATION_REF[modality], ""]
    lines += [
        "## Known limitations",
        "",
        "- Not clinically validated; no external validation performed.",
        "- A single global calibration temperature does not fix class-specific "
        "overconfidence - see docs/CALIBRATION_REPORT.md for this model's flagged class, "
        "if any.",
        "- Trained on a single public dataset; may not generalize to other scanners, "
        "populations, or acquisition protocols.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for modality in ["xray", "ct", "mri", "ultrasound", "ecg"]:
        card = render_model_card(modality)
        (OUT_DIR / f"{modality}.md").write_text(card)
        print(f"Wrote docs/model_cards/{modality}.md")


if __name__ == "__main__":
    main()
