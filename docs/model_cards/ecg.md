# Model Card - ecg

## Intended use

Research and portfolio demonstration only. Not validated for clinical use, not a medical device, and not a substitute for a qualified clinician's judgment. No external clinical validation has been performed.

## Training data

MIT-BIH Arrhythmia Database, pre-segmented 187-sample heartbeats (Kachuee preprocessing).

## Architecture

1D CNN over a 187-sample waveform.

## Performance (real test-set results)

```
Modality: ecg
Classes: N, S, V, F, Q
Overall test accuracy: 0.869 (95% CI 0.864-0.873, n=21892)
Test AUROC: 0.977
  N: precision=0.990, recall=0.860, specificity=0.957, f1=0.920, support=18118
  S: precision=0.241, recall=0.782, specificity=0.936, f1=0.369, support=556
  V: precision=0.834, recall=0.878, specificity=0.988, f1=0.855, support=1448
  F: precision=0.171, recall=0.920, specificity=0.967, f1=0.289, support=162
  Q: precision=0.810, recall=0.983, specificity=0.982, f1=0.888, support=1608
Calibration: temperature=0.762, ECE before=0.0558 -> after=0.0217, review threshold (flags predictions below this calibrated confidence, set at 90% validation coverage)=0.600
```

## Explainability

No Grad-CAM: a 1-D signal needs Integrated Gradients/occlusion sensitivity instead of the 2-D hook used here; not implemented in this project.

## Known limitations

- Not clinically validated; no external validation performed.
- A single global calibration temperature does not fix class-specific overconfidence - see docs/CALIBRATION_REPORT.md for this model's flagged class, if any.
- Trained on a single public dataset; may not generalize to other scanners, populations, or acquisition protocols.

