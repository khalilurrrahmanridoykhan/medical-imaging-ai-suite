# Explainability Notes (Phase 1 — Grad-CAM)

Grad-CAM (Selvaraju et al., ICCV 2017) is wired up for the three ResNet18 image
modalities — X-Ray, MRI, Ultrasound — via `explainability/grad_cam.py`, hooking each
model's last conv block (`layer4[-1]`). CT (3-D volume) and ECG (1-D signal) are
intentionally excluded: forcing a 2-D Grad-CAM onto either would not be a faithful
attribution method for their architectures (see `router/bootstrap.py` comments);
they need a 3-D/slice-wise and a 1-D (Integrated Gradients / occlusion) method
respectively, left for a later phase.

**What this heatmap is, and is not:** it shows which input pixels most increased the
model's score for the predicted class, via that conv layer's gradients. It is the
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

## Takeaways for later phases

- Prioritize **Phase 2 (BUSI lesion-mask Dice/IoU)** for ultrasound first — it's the
  modality where this qualitative review is most promising, and BUSI ships masks
  already.
- Treat the **X-Ray model's attention gap as a flag**, not just a footnote: accuracy
  alone (84.9%) was hiding this; don't present this model's confidence as evidence of
  sound visual reasoning in chat/UI copy.
- This review is 1 sample per class per modality — illustrative, not a validated
  benchmark. A larger-n qualitative pass (or CheXlocalize-style quantitative scoring
  once ground-truth masks exist) is still open work.
