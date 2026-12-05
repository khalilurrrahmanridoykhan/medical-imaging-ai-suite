# Research Report: Explainable, Reliability-Aware Multimodal Medical AI Suite

This is the consolidated write-up the roadmap's Phase 5 calls for
("methods, datasets, splits, metrics, limitations, error analysis,
confidence intervals, reproducibility artifacts"). It summarizes and
cross-references the detailed phase reports rather than repeating them;
every number below is sourced from a specific generated file, not
retyped from memory.

**This is a learning/portfolio project. Nothing here is validated for
clinical use, is a medical device, or should inform real patient
diagnosis or treatment decisions. No external clinical validation has
been performed.**

## 1. Methods

Five independently-trained classifiers, one per imaging/signal modality,
behind a shared router, FastAPI backend, and React chat UI:

| Modality | Architecture | Input |
|---|---|---|
| X-Ray | ResNet18 (ImageNet-pretrained) | 2-D RGB image |
| CT | 3-D CNN | 28×28×28 pre-cropped nodule patch (NoduleMNIST3D) |
| MRI | ResNet18 (ImageNet-pretrained) | 2-D RGB image |
| Ultrasound | ResNet18 (ImageNet-pretrained) | 2-D RGB image |
| ECG | 1-D CNN | 187-sample pre-segmented heartbeat |

Six capabilities were added on top of this baseline, in order, each with
its own acceptance check before the next started:

0. **Reproducibility** — seeded splits/RNG (`common/provenance.py`,
   seed=42), git commit + package versions recorded per training run.
1. **Visual explainability** — Grad-CAM (Selvaraju et al., ICCV 2017)
   for the three 2-D ResNet18 modalities (`explainability/grad_cam.py`).
2. **Localization/segmentation** — a small U-Net (Ronneberger et al.,
   2015) for ultrasound only, the one dataset here with pixel-level
   lesion masks (`localization/ultrasound_unet/`).
3. **Calibration/uncertainty** — temperature scaling (Guo et al., ICML
   2017), fit per-model on validation only (`common/calibration.py`).
4. **Evidence-grounded chat** — the chat LLM's system prompt built from
   each model's own metadata rather than hand-typed prose
   (`common/evidence.py`).
5. **Integration/audit/report** — a per-session case report and an
   append-only audit log tying 0–4 together (`common/report.py`,
   `common/audit.py`).

Per-phase detail and qualitative findings are in:
[docs/BASELINE_REPORT.md](BASELINE_REPORT.md),
[docs/EXPLAINABILITY_NOTES.md](EXPLAINABILITY_NOTES.md),
[docs/LOCALIZATION_NOTES.md](LOCALIZATION_NOTES.md),
[docs/CALIBRATION_REPORT.md](CALIBRATION_REPORT.md),
[docs/EVIDENCE_GROUNDING_NOTES.md](EVIDENCE_GROUNDING_NOTES.md),
[docs/AUDIT_AND_REPORTING_NOTES.md](AUDIT_AND_REPORTING_NOTES.md).

## 2. Datasets and splits

| Modality | Dataset | Test n | Split |
|---|---|---|---|
| X-Ray | Chest X-Ray Images (Pneumonia), Kaggle | 624 | Dataset's own train/val/test folders |
| CT | NoduleMNIST3D (MedMNIST v2) | 310 | Dataset's own official split |
| MRI | Brain Tumor MRI Dataset, Kaggle | 1,600 | Dataset's own Training/Testing folders |
| Ultrasound | BUSI (Al-Dhabyani et al. 2020) | 78 | Stratified 70/15/15, `random_state=42` |
| ECG | MIT-BIH Arrhythmia (Kachuee preprocessing) | 21,892 | Dataset's own train/test CSVs |

**Known limitation, not resolved by this project:** none of these
datasets ship a patient/record identifier alongside each sample, so
patient-level leakage between train/val/test cannot be checked or ruled
out — most acute for ECG, where the `shayanfazeli/heartbeat` CSV mirror
used here drops MIT-BIH's own patient IDs. See
`docs/BASELINE_REPORT.md`'s "Known limitations" section.

## 3. Metrics and confidence intervals

Per-class precision/recall/specificity/F1 plus a 95% Wilson-score CI on
overall accuracy, for all five models, computed straight from each
model's saved confusion matrix (`common/metrics.py`,
`scripts/baseline_report.py`):

| Model | Test accuracy (95% CI) | AUROC | Weakest class (recall) |
|---|---|---|---|
| xray | 0.849 (0.819–0.875), n=624 | 0.959 | NORMAL: 0.611 |
| ct | 0.810 (0.762–0.850), n=310 | 0.854 | malignant: precision 0.531 |
| mri | 0.951 (0.940–0.961), n=1600 | 0.990 | glioma: 0.825 |
| ultrasound | 0.910 (0.826–0.956), n=78 | 0.987 | normal: 0.786 |
| ecg | 0.869 (0.864–0.873), n=21892 | 0.977 | S: precision 0.241, F: precision 0.171 |

Segmentation (ultrasound U-Net, held-out test set, n=98):
**Dice 0.722, IoU 0.632, pixel sensitivity 0.781, specificity 0.973**
(`localization/ultrasound_unet/train.py`'s real training run).

Calibration (temperature scaling, test-set ECE before → after):
**xray 0.111→0.105, ct 0.096→0.049, mri 0.037→0.038, ultrasound
0.063→0.060, ecg 0.056→0.022** — full Brier/NLL table in
`docs/CALIBRATION_REPORT.md`. See
[docs/ABLATION_STUDIES.md](ABLATION_STUDIES.md) for what this ablation
does and doesn't show.

System engineering (real single-input latency on this machine, Apple
M2; `scripts/benchmark.py`, `docs/PERFORMANCE_BENCHMARK.md`): mean
latency ranges from ECG's 0.3 ms to MRI's 18.6 ms per prediction — all
five modalities predict in well under 50 ms, so inference latency is not
a bottleneck for this suite's current scale.

## 4. Error analysis

- **X-Ray NORMAL** (recall 0.611): over a third of healthy X-rays are
  flagged as pneumonia. Calibration barely moves this
  (`docs/CALIBRATION_REPORT.md`), and Grad-CAM heatmaps on real NORMAL
  samples land on non-lung regions rather than explaining *why*
  (`docs/EXPLAINABILITY_NOTES.md`) — three independent checks agree this
  is a real, unresolved weak spot, not an artifact of one method.
- **CT malignant** (precision 0.531): the model over-calls malignancy.
  Calibration *improves* this class's overall ECE contribution less than
  the model-wide number suggests — it specifically got slightly *more*
  overconfident on malignant predictions after calibration, a subgroup
  regression hidden by the improved aggregate ECE (0.096→0.049).
- **MRI glioma** (recall 0.825): most often confused with meningioma or
  notumor. A real misclassified glioma sample still had a Grad-CAM
  heatmap that correctly localized the true tumor region — the
  explanation outperformed the label on that one case.
- **Ultrasound U-Net**: on a real benign test sample, found the actual
  lesion at 100% pixel sensitivity but also hallucinated a second,
  spurious masked region elsewhere in the image — a distinct failure
  mode from "missed it" that a single Dice score does not surface.
- **ECG S/F classes** (precision 0.241 / 0.171): high recall, very low
  precision — the model over-flags rare arrhythmia types, trading
  specificity for sensitivity on classes with few training examples
  (556 and 162 test samples respectively, against 18,118 for the
  majority class N).

## 5. Reproducibility artifacts

- Seed (42) and git commit recorded per training run going forward
  (`common/provenance.py`); historical runs predating this are flagged
  as backfilled, not bit-for-bit reproducible, in `metadata.json`'s
  `reproducibility_note`.
- `docs/model_cards/<modality>.md` — one model card per modality,
  generated by `python -m scripts.model_cards` directly from each
  model's `metadata.json`, so it cannot silently drift from the deployed
  model the way hand-written documentation can.
- `logs/audit.jsonl` — append-only log of every predict/explain/
  localize/chat call (SHA-256 of the input, never the raw file), summarized
  by `python -m scripts.audit_report` into `docs/AUDIT_SUMMARY.md`.
- `GET /api/report/{session_id}` — a per-prediction case report bundling
  the prediction, real model evidence, and any Grad-CAM/U-Net results
  that session ran, downloadable from the chat UI.
- All of the above are re-runnable: `python -m scripts.baseline_report`,
  `python -m scripts.calibration_report`, `python -m scripts.model_cards`,
  `python -m scripts.benchmark`, `python -m scripts.audit_report`.

## 6. Limitations (consolidated)

- **No clinical validation.** Every disclaimer in this project says so;
  this report is not an exception.
- **Single public dataset per modality.** No evidence these models
  generalize to other scanners, populations, or acquisition protocols.
- **No patient-level split audit** (see §2).
- **A global calibration temperature cannot fix a class-specific
  problem** — demonstrated concretely for CT malignant, X-Ray NORMAL,
  and MRI glioma (§4, `docs/CALIBRATION_REPORT.md`).
- **Grad-CAM is correlational, not causal**, and was shown to actively
  mislead for X-Ray — explainability must be checked per model, not
  assumed from the method's reputation (§4, `docs/EXPLAINABILITY_NOTES.md`).
- **The evidence-grounded chat prompt is a constraint, not a
  guarantee** — a local 7B Ollama model can still ignore the grounding
  instruction; this project does not implement output-side fact-checking
  (`docs/EVIDENCE_GROUNDING_NOTES.md`).
- **No auth on `/api/report/{session_id}`**, and sessions are in-memory
  (lost on restart) — acceptable for a single-user local demo, not for
  multi-tenant deployment (`docs/AUDIT_AND_REPORTING_NOTES.md`).
- **No PDF export or audit-log retention policy** — out of scope for
  this roadmap; both are easy later additions if needed.

External clinical validation, regulatory review, and privacy/
de-identification requirements remain explicit future work, not
addressed by this project.
