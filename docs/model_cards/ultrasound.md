# Model Card - ultrasound

## Intended use

Research and portfolio demonstration only. Not validated for clinical use, not a medical device, and not a substitute for a qualified clinician's judgment. No external clinical validation has been performed.

## Training data

Dataset of Breast Ultrasound Images (BUSI) - Al-Dhabyani et al., Data in Brief 2020.

## Architecture

ResNet18 (ImageNet-pretrained, fine-tuned), 2D RGB input.

## Performance (real test-set results)

```
Modality: ultrasound
Classes: normal, benign, malignant
Overall test accuracy: 0.910 (95% CI 0.826-0.956, n=78)
Test AUROC: 0.987
  normal: precision=0.917, recall=0.786, specificity=0.984, f1=0.846, support=14
  benign: precision=1.000, recall=0.907, specificity=1.000, f1=0.951, support=43
  malignant: precision=0.778, recall=1.000, specificity=0.895, f1=0.875, support=21
Calibration: temperature=1.259, ECE before=0.0628 -> after=0.0599, review threshold (flags predictions below this calibrated confidence, set at 90% validation coverage)=0.767
```

## Explainability

Grad-CAM (see docs/EXPLAINABILITY_NOTES.md) - localized well onto real lesions on reviewed samples.

## Localization

U-Net lesion segmentation (see docs/LOCALIZATION_NOTES.md) - test Dice 0.722, IoU 0.632; on one reviewed benign sample it found the real lesion but also hallucinated a second, spurious region.

## Known limitations

- Not clinically validated; no external validation performed.
- A single global calibration temperature does not fix class-specific overconfidence - see docs/CALIBRATION_REPORT.md for this model's flagged class, if any.
- Trained on a single public dataset; may not generalize to other scanners, populations, or acquisition protocols.

