# Model Card - ct

## Intended use

Research and portfolio demonstration only. Not validated for clinical use, not a medical device, and not a substitute for a qualified clinician's judgment. No external clinical validation has been performed.

## Training data

NoduleMNIST3D (MedMNIST v2) - pre-cropped 28x28x28 lung-nodule patches, not whole scans.

## Architecture

3D CNN over a 28x28x28 voxel patch.

## Performance (real test-set results)

```
Modality: ct
Classes: benign, malignant
Overall test accuracy: 0.810 (95% CI 0.762-0.849, n=310)
Test AUROC: 0.854
  benign: precision=0.908, recall=0.846, specificity=0.672, f1=0.876, support=246
  malignant: precision=0.531, recall=0.672, specificity=0.846, f1=0.593, support=64
Calibration: temperature=0.650, ECE before=0.0964 -> after=0.0485, review threshold (flags predictions below this calibrated confidence, set at 90% validation coverage)=0.630
```

## Explainability

No Grad-CAM: a 3-D volume needs 3-D/slice-wise attribution instead of the 2-D hook used here; not implemented in this project.

## Known limitations

- Not clinically validated; no external validation performed.
- A single global calibration temperature does not fix class-specific overconfidence - see docs/CALIBRATION_REPORT.md for this model's flagged class, if any.
- Trained on a single public dataset; may not generalize to other scanners, populations, or acquisition protocols.

