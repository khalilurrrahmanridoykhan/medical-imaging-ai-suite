# Model Card - xray

## Intended use

Research and portfolio demonstration only. Not validated for clinical use, not a medical device, and not a substitute for a qualified clinician's judgment. No external clinical validation has been performed.

## Training data

Chest X-Ray Images (Pneumonia) - Kaggle (paultimothymooney/chest-xray-pneumonia).

## Architecture

ResNet18 (ImageNet-pretrained, fine-tuned), 2D RGB input.

## Performance (real test-set results)

```
Modality: xray
Classes: NORMAL, PNEUMONIA
Overall test accuracy: 0.849 (95% CI 0.819-0.875, n=624)
Test AUROC: 0.959
  NORMAL: precision=0.979, recall=0.611, specificity=0.992, f1=0.753, support=234
  PNEUMONIA: precision=0.810, recall=0.992, specificity=0.611, f1=0.892, support=390
Calibration: temperature=1.044, ECE before=0.1108 -> after=0.1052, review threshold (flags predictions below this calibrated confidence, set at 90% validation coverage)=0.979
```

## Explainability

Grad-CAM (see docs/EXPLAINABILITY_NOTES.md) - heatmaps landed on non-lung regions in both real samples reviewed; a documented, unresolved limitation of this model, not of Grad-CAM in general.

## Known limitations

- Not clinically validated; no external validation performed.
- A single global calibration temperature does not fix class-specific overconfidence - see docs/CALIBRATION_REPORT.md for this model's flagged class, if any.
- Trained on a single public dataset; may not generalize to other scanners, populations, or acquisition protocols.

