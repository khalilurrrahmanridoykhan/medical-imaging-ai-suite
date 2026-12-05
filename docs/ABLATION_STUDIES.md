# Phase 5 — Ablation Studies

The roadmap asks for three ablations: baseline vs Grad-CAM, baseline vs
calibration, and baseline chat vs evidence-grounded chat. Each is
reported honestly for what it actually is — two of these don't change a
number (Grad-CAM and the chat prompt are both post-hoc layers on a
frozen classifier), so "ablation" there means a qualitative/structural
comparison, not a fabricated accuracy delta.

## 1. Baseline vs Grad-CAM

Grad-CAM is a post-hoc attribution method computed on an already-frozen
classifier — adding or removing it cannot change `predict()`'s accuracy,
AUROC, or confusion matrix by definition, since the Grad-CAM hook never
touches the forward pass's output logits. There is no accuracy "delta"
to report here; the meaningful comparison is whether the explanation is
*trustworthy enough to act on*, which was tested qualitatively on real
held-out samples in [docs/EXPLAINABILITY_NOTES.md](docs/EXPLAINABILITY_NOTES.md):

- X-Ray: heatmaps landed on non-lung regions in both samples reviewed —
  a concrete failure, found only because this comparison was made on
  real images rather than assumed to work from the method's reputation.
- MRI: localized correctly onto the real tumor region, including on a
  sample the classifier itself misclassified (glioma → meningioma) —
  the heatmap was more trustworthy than the label in that case.
- Ultrasound: localized well onto real lesions.

**Conclusion:** Grad-CAM's value is model-and-modality-specific, not a
given. X-Ray's result means its heatmap should not currently be trusted
as a lesion locator even though the underlying classifier works
reasonably well (84.9% accuracy) — explainability and accuracy are
separate axes that must each be checked, not inferred from each other.

## 2. Baseline vs calibration (temperature scaling)

This is a real, numeric ablation: the same test-set logits, scored once
with `T=1.0` (baseline/uncalibrated) and once with each model's own
fitted temperature (from `scripts/calibration_report.py`, fit on
validation only, never on test). Full table in
[docs/CALIBRATION_REPORT.md](docs/CALIBRATION_REPORT.md); summarized here:

| Model      | T     | ECE before → after  | Brier before → after | NLL before → after  |
|------------|-------|----------------------|------------------------|----------------------|
| xray       | 1.044 | 0.1108 → 0.1052       | 0.2500 → 0.2485        | 0.5987 → 0.5783       |
| ct         | 0.650 | 0.0964 → 0.0485       | 0.2797 → 0.2644        | 0.4427 → 0.4105       |
| mri        | 0.932 | 0.0372 → 0.0384        | 0.0853 → 0.0860         | 0.3321 → 0.3537        |
| ultrasound | 1.259 | 0.0628 → 0.0599       | 0.1265 → 0.1233        | 0.2360 → 0.2271       |
| ecg        | 0.762 | 0.0558 → 0.0217       | 0.2073 → 0.2003        | 0.3838 → 0.3700       |

**Conclusion:** calibration helps on 4/5 models (ECE drops) and very
slightly hurts MRI's ECE (0.0372 → 0.0384) while still improving nothing
there — a legitimate example of temperature scaling not being free. More
importantly, model-wide ECE hides subgroup regressions: calibrating CT
improved its *overall* ECE by more than half (0.0964 → 0.0485) while
making its own flagged weak class (malignant) *more* overconfident — see
`docs/CALIBRATION_REPORT.md`'s "Key findings" section. The ablation that
matters here isn't "did the average number improve" but "did it improve
for the subgroup the model is worst at," and for CT the answer is no.

## 3. Baseline chat vs evidence-grounded chat

Before Phase 4 (`git show a0ee731:chat/assistant.py`), the system prompt
for a flagged X-Ray NORMAL prediction at 96.15% confidence read:

```
You are a plain-language explainer for a xray AI model's result.
Model info: Pneumonia detector (Normal vs Pneumonia). Test accuracy 84.9%, AUROC
0.959. High sensitivity (99.2%) but weak specificity (61.1%): it
flags over a third of healthy X-rays as pneumonia.
This model's prediction on the given input: label=NORMAL, confidence=0.962.
Important: <disclaimer>
Answer the user's questions...
```

The current prompt for the identical scenario (real output of
`build_system_prompt`, not retyped):

```
You are a plain-language explainer for a xray AI model's result.
EVIDENCE
-- Historical model performance (real test-set results) --
Modality: xray
Classes: NORMAL, PNEUMONIA
Overall test accuracy: 0.849 (95% CI 0.819-0.875, n=624)
Test AUROC: 0.959
  NORMAL: precision=0.979, recall=0.611, specificity=0.992, f1=0.753, support=234
  PNEUMONIA: precision=0.810, recall=0.992, specificity=0.611, f1=0.892, support=390
Calibration: temperature=1.044, ECE before=0.1108 -> after=0.1052, review threshold (...)=0.979
-- This prediction --
Predicted label: NORMAL
Raw confidence: 0.9615
Calibrated confidence: 0.8870
Uncertainty flag: review_needed
Full probability distribution: NORMAL=0.9615, PNEUMONIA=0.0385
Important: <disclaimer>
Ground every factual claim in the EVIDENCE block above, or in an attached image. If asked
something the evidence does not cover ... say plainly that you don't have that
information rather than guessing or inventing a number...
This specific prediction's calibrated confidence fell below this model's review
threshold ... flag to the user early...
Answer the user's questions...
```

| | Baseline (pre-Phase-4) | Evidence-grounded (current) |
|---|---|---|
| Distinct, traceable facts given to the LLM | 4 (accuracy, AUROC, 2 hand-typed sensitivity/specificity numbers) | 15 (accuracy+CI, AUROC, 2×4 per-class metrics, temperature, ECE before/after, review threshold, raw confidence, calibrated confidence, uncertainty flag, full probability distribution) |
| Source of those facts | Hand-typed prose, written once, never re-checked against retraining | Read live from `weights/xray_metadata.json` on every session |
| Per-class breakdown available to the LLM | No | Yes (precision/recall/specificity/F1/support per class) |
| Knows this *specific* prediction's calibrated confidence | No (doesn't exist pre-Phase-3) | Yes |
| Told explicitly to say "I don't know" rather than guess | No | Yes (`GROUNDING_INSTRUCTIONS`) |
| Can ground answers about a Grad-CAM/U-Net result the user just saw | No (not wired to chat at all) | Yes, when `attach_explain`/`attach_localize` ran |

**Conclusion:** this isn't a claim that the LLM hallucinates less in
practice — that would need live model output scored by a human or a
second judge, which this project doesn't attempt (no Ollama model is
pulled in this environment; see `docs/EVIDENCE_GROUNDING_NOTES.md`'s
"known limitation" section). What's verifiable without running the LLM
is structural: the new prompt gives the model roughly 4x the distinct,
source-of-truth facts, explicitly instructs it to refuse to guess beyond
them, and is the only version of the two that can ever be correct about
calibration or uncertainty, because the baseline prompt predates those
fields existing at all.
