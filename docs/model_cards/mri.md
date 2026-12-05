# Model Card - mri

## Intended use

Research and portfolio demonstration only. Not validated for clinical use, not a medical device, and not a substitute for a qualified clinician's judgment. No external clinical validation has been performed.

## Training data

Brain Tumor MRI Dataset - Kaggle (masoudnickparvar/brain-tumor-mri-dataset).

## Architecture

ResNet18 (ImageNet-pretrained, fine-tuned), 2D RGB input.

## Performance (real test-set results)

```
Modality: mri
Classes: glioma, meningioma, notumor, pituitary
Overall test accuracy: 0.951 (95% CI 0.940-0.961, n=1600)
Test AUROC: 0.990
  glioma: precision=0.994, recall=0.825, specificity=0.998, f1=0.902, support=400
  meningioma: precision=0.899, recall=0.983, specificity=0.963, f1=0.939, support=400
  notumor: precision=0.935, recall=1.000, specificity=0.977, f1=0.966, support=400
  pituitary: precision=0.990, recall=0.998, specificity=0.997, f1=0.994, support=400
Calibration: temperature=0.932, ECE before=0.0372 -> after=0.0384, review threshold (flags predictions below this calibrated confidence, set at 90% validation coverage)=0.996
```

## Explainability

Grad-CAM (see docs/EXPLAINABILITY_NOTES.md) - localized well onto the real tumor region on reviewed samples, including a misclassified glioma case.

## Known limitations

- Not clinically validated; no external validation performed.
- A single global calibration temperature does not fix class-specific overconfidence - see docs/CALIBRATION_REPORT.md for this model's flagged class, if any.
- Trained on a single public dataset; may not generalize to other scanners, populations, or acquisition protocols.

