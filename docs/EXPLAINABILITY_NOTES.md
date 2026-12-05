# Explainability Notes (Phase 1 — Grad-CAM and Integrated Gradients)

Grad-CAM (Selvaraju et al., ICCV 2017) is wired up for the three ResNet18 image
modalities — X-Ray, MRI, Ultrasound — via `explainability/grad_cam.py`, hooking each
model's last conv block (`layer4[-1]`). CT (3-D volume) and ECG (1-D signal) use
Integrated Gradients instead (Sundararajan et al., ICML 2017,
`explainability/integrated_gradients.py`) — a 2-D Grad-CAM would not be a faithful
attribution method for either architecture, but Integrated Gradients is model-agnostic
and works on any differentiable model regardless of input dimensionality.

**What these attributions are, and are not:** they show which input pixels/voxels/
samples most increased the model's score for the predicted class. They are the
model's own attribution, not a radiologist-verified lesion boundary, and not proof the
model's reasoning is medically sound — a model can be "right for the wrong reason."
Every `explain()` result carries this caveat in its `limitation` field; treat the
heatmap as a debugging aid, not a diagnosis.

## Qualitative review (one real test-set sample per class shown below)

### X-Ray — heatmap lands on non-lung regions in both samples

| Pneumonia (correct, 99.99% conf.) | Normal (correct, 99.99% conf.) |
|---|---|
| ![](explainability_samples/xray_pneumonia.png) | ![](explainability_samples/xray_normal.png) |

Neither heatmap sits on the central lung fields where pneumonia opacity would
actually appear. The pneumonia sample's hot region is at the upper-right
shoulder/clavicle; the normal sample's is sub-diaphragmatic, over the upper
abdomen. **This is a real, somewhat concerning finding**, not a cherry-picked
negative example: it suggests the X-Ray model may be leaning on peripheral
cues (positioning, soft tissue, image borders) rather than lung parenchyma —
plausible given this model's README-documented 61.1% specificity (it already
over-flags normal X-rays). This is exactly the kind of gap Grad-CAM is meant
to surface, and it argues for prioritizing a radiologist-annotated localization
dataset (VinDr-CXR / CheXlocalize, Phase 2) before trusting this model's
*reasoning*, even though its pneumonia-detection *accuracy* is reasonable.

### MRI — heatmap localizes well on an actual lesion, even when misclassified

| Glioma test sample, model predicted **meningioma** (78.8% conf.) | No-tumor (correct, 99.9% conf.) |
|---|---|
| ![](explainability_samples/mri_glioma_misclassified_as_meningioma.png) | ![](explainability_samples/mri_notumor.png) |

This glioma sample is one of the README-documented glioma/meningioma
confusions (glioma recall is only 82.5%). Even so, the heatmap sharply
localizes onto the actual visible mass lesion in the right hemisphere — the
model is "looking at the right place" and getting the fine-grained class
wrong, not looking at an irrelevant region and getting lucky. That's a
meaningfully different (more encouraging) failure mode than the X-Ray case
above. On the no-tumor sample, attribution is diffuse along the symmetric
ventricle/skull contours rather than any single hotspot — expected, since
there is no focal abnormality for a correct "no tumor" call to localize.

### Ultrasound — clean localization on the malignant lesion, diffuse on normal

| Malignant (correct, 99.98% conf.) | Normal (correct, 99.99% conf.) |
|---|---|
| ![](explainability_samples/ultrasound_malignant.png) | ![](explainability_samples/ultrasound_normal.png) |

The malignant sample's heatmap tightly matches the visible hypoechoic lesion
— the strongest localization result of the three modalities reviewed here.
The normal sample's attribution instead spreads across two separate
brighter-tissue patches with no lesion present, consistent with the model
reading general tissue texture rather than fixating on a false lesion.

### CT — real malignant nodule misclassified as benign at 100% confidence, and the attribution misses the visible nodule

| Real malignant test sample (NoduleMNIST3D #7), model predicted **benign** (100.0% conf.) |
|---|
| ![](explainability_samples/ct_malignant_real.png) |

This is a real test-set sample (not synthetic), extracted directly from the cached
`nodulemnist3d.npz` test split. The dark, roughly oval nodule structure is clearly
visible in the lower half of the max-intensity projection. The Integrated Gradients
attribution (the dotted pattern) sits almost entirely in the *upper* half of the image,
barely overlapping the visible nodule — the same kind of attention/structure mismatch
found for X-Ray, and arguably more concerning here because the underlying prediction is
also wrong, and wrong with 100% raw confidence (calibration brings this down, but not
by much — see `docs/CALIBRATION_REPORT.md`'s CT section). This single real sample is
consistent with CT already being documented as this suite's weakest model (67%
malignant-class sensitivity, `docs/BASELINE_REPORT.md`): the explanation evidence here
does not contradict that finding, it reinforces it.

### ECG — attribution concentrates on the actual non-zero waveform, not the zero-padding

| Real V (ventricular) test sample, model predicted **V** (93.2% conf.) |
|---|
| ![](explainability_samples/ecg_V_real.png) |

Real test-set row from `modalities/ecg/data/mitbih_test.csv`. The Kachuee
preprocessing pads each 187-sample window with zeros after the actual heartbeat
waveform ends — visible here as the flat line and uniform blue background on the
right ~60% of the image. The Integrated Gradients attribution (vertical color bands)
concentrates almost entirely on the left portion, where the real waveform complex is,
and is near-zero over the zero-padded region. This is the one result in this follow-up
pass that looks like a plausible, non-concerning explanation — the model is not
visibly keying off the padding artifact on this sample.

## Takeaways

- Treat the **X-Ray and CT attention gaps as flags**, not just footnotes: accuracy
  alone (84.9% / 81.0%) was hiding these; don't present either model's confidence as
  evidence of sound visual reasoning in chat/UI copy. CT's case is the more serious
  one of the two — a real test sample was both misclassified *and* mis-attributed.
- Ultrasound and ECG are the two results here that look trustworthy on the one real
  sample reviewed each; MRI is a mixed but encouraging case (wrong label, right
  localization).
- This review is 1 sample per class/modality — illustrative, not a validated
  benchmark. A larger-n qualitative pass (or CheXlocalize-style quantitative scoring
  once ground-truth masks exist for more modalities) is still open work.
