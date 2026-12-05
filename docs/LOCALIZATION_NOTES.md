# Localization Notes (Phase 2 — annotation inventory & BUSI U-Net)

## Dataset annotation matrix

What each of this repo's five datasets actually ships, not what a classifier could in
principle be pointed at — image-level labels do not imply pixel-level ground truth, and
Phase 2 of the reliability roadmap explicitly warns against claiming localization without it.

| Modality | Dataset used here | Annotation available | Localization possible here? |
|---|---|---|---|
| X-Ray | Kaggle `chest-xray-pneumonia` | Class label only | No — would need a separate dataset (VinDr-CXR bounding boxes or CheXlocalize expert segmentation masks), not yet downloaded/credentialed here |
| CT | MedMNIST NoduleMNIST3D | Class label only (already a pre-cropped 28³ nodule-candidate patch) | No — there's no further object to localize within an already-cropped patch |
| MRI | Kaggle `brain-tumor-mri-dataset` | Class label only | No — this Kaggle mirror ships no tumor mask or box |
| Ultrasound | BUSI (`breast-ultrasound-images-dataset`) | Class label **+ pixel-level lesion mask** (`*_mask.png`, some images have multiple mask files for multifocal lesions) | **Yes** — the only one of the five with ground truth to train/score against |
| ECG | Kaggle `heartbeat` (MIT-BIH) | Class label only, 1-D signal | Not applicable in the image-segmentation sense; a 1-D attribution method (Integrated Gradients/occlusion) is the Phase 1-style analogue, not a Phase 2 localization task |

**So only ultrasound gets a Phase 2 localization model in this pass.** X-Ray localization
(VinDr-CXR/CheXlocalize) is real future work, not implemented here — it needs a new
dataset download and its own license/DUA review before any training happens.

## BUSI U-Net baseline

`localization/ultrasound_unet/` trains a small 4-stage U-Net (`model.py`) on BUSI's
benign + malignant images only (647 of 780 total; `normal` has no lesion to segment, see
`data.py`). Multifocal masks are unioned into one binary mask per image. Loss is
BCE + soft-Dice (BCE alone is dominated by background pixels in a sparse lesion mask).

**Known limitation carried over from Phase 0:** BUSI ships no patient identifiers, so
patient-level train/val/test separation cannot be verified here either — same caveat as
the classifier's split, now applying to segmentation too. The split is a fresh 70/15/15
stratified split (`random_state=42`), independent of the classifier's split.

### Test-set metrics

Held-out test set, n=98 images (70/15/15 stratified split, `random_state=42`), 60 epochs,
best checkpoint selected by validation Dice:

| Dice | IoU | Pixel sensitivity | Pixel specificity |
|---|---|---|---|
| 0.722 | 0.632 | 0.781 | 0.973 |

This is a genuine small-U-Net-from-scratch baseline (no pretrained encoder, ~450 training
images) — reasonable but below published BUSI segmentation results that use pretrained
backbones or heavier augmentation. Treat it as a first baseline to improve on, not a final
number.

### Qualitative review (two real held-out test samples)

| Benign — ground truth | Benign — predicted |
|---|---|
| ![](localization_samples/benign_ground_truth_mask.png) | ![](localization_samples/benign_predicted_mask.png) |

Dice 0.506, IoU 0.338, sensitivity 1.0. The model found the real lesion (top-left, fully
covered — hence perfect sensitivity) but also hallucinated a second, spurious small region
elsewhere in the image with no lesion there. That false positive, not a missed lesion, is
what drags Dice/IoU down on this sample — a meaningfully different failure mode than "didn't
find it," worth keeping in mind before trusting a single predicted region as "the" lesion.

| Malignant — ground truth | Malignant — predicted |
|---|---|
| ![](localization_samples/malignant_ground_truth_mask.png) | ![](localization_samples/malignant_predicted_mask.png) |

Dice 0.827, IoU 0.706, sensitivity 0.926. The predicted mask's shape closely tracks the
actual lesion boundary — the strongest result of the two samples reviewed, and consistent
with the Phase 1 Grad-CAM finding that malignant ultrasound cases tend to localize well.

**Takeaway:** promising on real lesions, but the benign case's spurious second region is a
concrete, reproducible failure mode to track as more qualitative review accumulates — not
just "needs more training," since it already fully covered the true lesion by the time it
over-predicted elsewhere.

## Using it

```bash
python -m localization.ultrasound_unet.train --epochs 60   # writes localization/ultrasound_unet/out/
python -m router.localize --input lesion.png --modality ultrasound --out mask_overlay.png
```

`router.registry.LOCALIZE_REGISTRY` only has an `"ultrasound"` entry; `POST /api/localize`
returns 400 for any other modality with a pointer to this file.

## X-Ray bounding-box localization: assessed, explicitly deferred

The roadmap's reading list cites VinDr-CXR (radiologist-annotated bounding boxes on chest
X-rays) as the dataset that would let X-Ray get a Phase 2 localization model too, which
would be valuable given the Phase 1 finding that X-Ray's Grad-CAM heatmaps land on
non-lung regions. This was assessed, not silently skipped: as of this note, the local
environment has no Kaggle API credentials configured (`kaggle.json` absent) and only
~15 GB of free disk, and VinDr-CXR is a multi-gigabyte DICOM dataset on PhysioNet/Kaggle
requiring credentialed access. Beyond the download itself, X-Ray bounding-box localization
needs an object-detection model trained from scratch (there is no existing segmentation
head to reuse the way BUSI's masks fed straight into a U-Net here) — a substantially larger
scope than anything else in this phase. This is recorded as explicit future work
(`docs/RESEARCH_REPORT.md`, `paper/paper.tex`'s Limitations section), not attempted
partially with an under-provisioned subset that would produce an unreliable model and an
unjustified sense of completeness.
