# Phase 4 — Evidence-Grounded LLM Chat

## What changed

Before this phase, `chat/assistant.py` told the LLM about a modality's
reliability using a hand-typed prose paragraph per modality
(`MODALITY_CONTEXT`). That text was accurate the day it was written, but
nothing kept it in sync with the real numbers in
`docs/BASELINE_REPORT.md` or `docs/CALIBRATION_REPORT.md` — a model could
be retrained with a different accuracy and the chat prompt would quietly
keep citing the old figure. The prompt also never told the LLM the full
probability distribution, let alone anything about a Grad-CAM heatmap or
U-Net segmentation the user had just looked at — those lived only in the
frontend, as images, invisible to the chat.

`common/evidence.py` replaces the hand-typed text with evidence read
straight from the same files the rest of the roadmap already treats as
ground truth:

- **Historical model performance** — `load_model_evidence(modality)`
  reads `weights/<name>_metadata.json` (the file `train.py` and
  `scripts/calibration_report.py` actually write) and pulls
  `test_accuracy` + its 95% CI, `test_auroc`, `per_class_metrics`
  (precision/recall/specificity/f1/support per class), and the
  `calibration` block (temperature, ECE before/after, review threshold).
- **This prediction** — label, raw confidence, calibrated confidence,
  uncertainty flag, and the full per-class probability distribution.
- **Visual explanation** — when `/api/explain` was called on this
  session, the Grad-CAM target class and its `limitation` text.
- **Lesion localization** — when `/api/localize` was called, the
  predicted lesion area fraction, ground-truth test-set Dice/IoU if
  available, and its `limitation` text.

`build_system_prompt()` concatenates these into one `EVIDENCE` block,
followed by an explicit grounding instruction:

> Ground every factual claim in the EVIDENCE block above, or in an
> attached image. If asked something the evidence does not cover... say
> plainly that you don't have that information rather than guessing or
> inventing a number. When you state a number, use exactly the value
> given in EVIDENCE.

`ChatSession` now exposes `attach_explain(result)` and
`attach_localize(result)`, which fold a new result into the session and
rebuild the system prompt in place (`history[0]`). `backend/main.py`'s
`/api/explain` and `/api/localize` accept an optional `session_id` and
call these when the frontend supplies the session id `/api/predict`
returned — so a user who runs Analyze (prediction + Grad-CAM + U-Net all
in one click, per Phase 1/2) gets a chat session whose evidence already
includes everything they just saw, not just the raw prediction.

## Why this matters, concretely

The old prompt could only ever say "this model's accuracy is ~91%,
AUROC 0.987" verbatim from a string someone typed once. The new prompt
sends the LLM the model's real per-class breakdown, so it can correctly
answer something like "how good is this model specifically at catching
malignant cases?" with the actual recall (1.000, from the test-set
confusion matrix) rather than the one overall accuracy number — and if
retrained, the number updates automatically because it's read from the
live `metadata.json`, not retyped.

It also closes a real gap: a user who clicked Analyze and got a Grad-CAM
heatmap could ask "what does the heatmap show?" and the old assistant had
no way to know a heatmap had even been generated — it would have had to
guess or deflect generically. Now the fact that Grad-CAM/U-Net ran, on
which target class, and its documented limitation, are explicit facts in
the prompt.

## Verified behavior (real backend, in-process)

Ran a real prediction + localize call through `backend.main`'s actual
FastAPI app (not mocked) on a real BUSI ultrasound image
(`malignant (185).png`), then inspected the exact system prompt built
for that session before any chat message was sent:

```
EVIDENCE
-- Historical model performance (real test-set results) --
Modality: ultrasound
Classes: normal, benign, malignant
Overall test accuracy: 0.910 (95% CI 0.826-0.956, n=78)
Test AUROC: 0.987
  normal: precision=0.917, recall=0.786, specificity=0.984, f1=0.846, support=14
  benign: precision=1.000, recall=0.907, specificity=1.000, f1=0.951, support=43
  malignant: precision=0.778, recall=1.000, specificity=0.895, f1=0.875, support=21
Calibration: temperature=1.259, ECE before=0.0628 -> after=0.0599, review threshold (...)=0.767
-- This prediction --
Predicted label: malignant
Raw confidence: 0.9683
Calibrated confidence: 0.9371
Uncertainty flag: ok
Full probability distribution: malignant=0.9683, benign=0.0315, normal=0.0002
-- Lesion localization --
Lesion localization (U-Net segmentation) was generated for this prediction.
Predicted lesion area fraction of image: 0.1489
Limitation: A predicted lesion mask from a small U-Net baseline, not a
radiologist-verified segmentation. Dice/IoU are only reported against
this dataset's own annotations.
```

Every number in that block traces to a real file on disk
(`weights/ultrasound_metadata.json`) or a real inference call made
seconds earlier — none of it is retyped prose.

## Known limitation

The grounding instruction is a prompt-level constraint, not a hard
guarantee: a local 7B Ollama model can still ignore the instruction and
hallucinate under adversarial or unusual questioning. This phase makes
hallucination easy to catch (every claim should be traceable to the
EVIDENCE block, so a wrong answer is checkable against it) and harder to
trigger by accident (the model no longer has to invent numbers that
simply weren't given to it before), but it does not formally verify the
LLM's output against the evidence at generation time — that would need
output-side fact-checking, which is out of scope for this phase.
