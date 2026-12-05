# Phase 5 — Integration, Audit, and Report

This is the roadmap's final phase: tying Phase 0–4 together into one
coherent product rather than five separate capabilities that happen to
share a codebase.

## 1. Integration

Before this phase, `/api/explain` and `/api/localize` folded their
results into a chat session's evidence (Phase 4) but had a real bug: the
code popped the heatmap/mask's base64 image off the result dict *before*
calling `session.attach_explain()`/`attach_localize()`, so the session
never actually received the image — only the text fields. Fixed by
reordering (`backend/main.py`): attach first (it copies out the image
itself), pop second. Caught by writing the Phase 5 case report, which
needed those images and got `None` until this was fixed.

`DISCLAIMER` also used to be defined twice — once in `chat/assistant.py`,
and implicitly re-typed here for the report. It now lives once in
`common/evidence.py`, imported by both `chat/assistant.py` and
`common/report.py`, so the chat system prompt and the case report always
state the same disclaimer verbatim.

## 2. Audit

`common/audit.py` appends one JSON line per `predict`/`explain`/
`localize`/`chat` call to `logs/audit.jsonl` (gitignored — it's
per-machine runtime data, like `weights/*.json` already was). Every
entry carries a UTC timestamp, the event type, the `session_id`, the
modality, and — for predict/explain/localize — a SHA-256 fingerprint of
the uploaded file (`input_sha256`), never the raw image: enough to prove
"this exact file was analyzed at this time" without storing anything
that looks like patient data. Chat turns log only `question_length` and
`has_image`, not the question text itself.

`scripts/audit_report.py` aggregates the log into per-modality counts
(predictions, review-needed rate, explain/localize/chat calls, errors)
and writes `docs/AUDIT_SUMMARY.md`. Run it with:

```
python -m scripts.audit_report
```

A real run of predict → explain → localize on one ultrasound image
(reset logs/audit.jsonl first) produced exactly this, with no numbers
invented for this document:

```jsonl
{"timestamp": "2026-12-05T17:57:05.846380+00:00", "event": "predict", "session_id": "84d3ae0b-...", "modality": "ultrasound", "input_sha256": "a2459abd...", "label": "malignant", "confidence": 0.9682759046554565, "calibrated_confidence": 0.9371199607849121, "uncertainty_flag": "ok", "model_version": "1.0.0"}
{"timestamp": "2026-12-05T17:57:05.930036+00:00", "event": "explain", "session_id": "84d3ae0b-...", "modality": "ultrasound", "input_sha256": "a2459abd...", "target_class": "malignant"}
{"timestamp": "2026-12-05T17:57:05.985749+00:00", "event": "localize", "session_id": "84d3ae0b-...", "modality": "ultrasound", "input_sha256": "a2459abd...", "lesion_area_fraction": 0.14892578125}
```

```
# Audit Summary

Total logged events: 3

| Modality   | Predictions | Review needed | Explain calls | Localize calls | Chat turns | Errors |
|------------|-------------|----------------|----------------|------------------|------------|--------|
| ultrasound | 1           | 0              | 1              | 1                | 0          | 0      |
```

All three events share the same `input_sha256`, confirming they really
were triggered by the same uploaded file across three separate HTTP
calls.

## 3. Report

`common/report.py` builds a single case report document for one chat
session, reusing `common/evidence.py`'s own `format_*` functions — the
same text the chat LLM is grounded in (Phase 4), not a second,
independently-maintained description of the result. `GET
/api/report/{session_id}` returns `{generated_at, markdown}`; the
frontend's new "Download case report" button (in the prediction card,
next to "Analyze") fetches it and saves it as a `.md` file.

The report has up to four sections: the prediction (label, raw and
calibrated confidence, uncertainty flag, full probability distribution),
the model's real test-set performance (accuracy + CI, AUROC, per-class
precision/recall/specificity/F1, calibration), and — only if the session
actually ran them — the Grad-CAM heatmap (with the image embedded as a
markdown data URL) and the U-Net lesion mask (same). A session that
never called `/api/explain` or `/api/localize` gets a shorter report with
just the first two sections; nothing is fabricated to fill a section
that wasn't run.

Verified end-to-end against the real FastAPI app (not mocked): predicted
on a real malignant BUSI ultrasound image, called explain and localize
with that session's id, then fetched `/api/report/{session_id}` and got
back a report whose prediction section, performance table, and embedded
Grad-CAM PNG were all real — see the markdown excerpt above the audit
log in this document's git history, or regenerate it with
`python -m pytest tests/test_backend_report.py -q` (automated) or the
one-off script pattern in this file's own verification run.

## What Phase 5 does not do

- **No auth.** `/api/report/{session_id}` returns a case report to
  anyone holding a `session_id` — fine for a single-user local demo, not
  for a multi-tenant deployment. Sessions are also in-memory and vanish
  on restart, same limitation `/api/chat` already had.
- **No PDF export.** The report is Markdown with embedded base64
  images; it renders fine in any Markdown viewer/GitHub, but there's no
  dedicated PDF pipeline here — out of scope for a reliability-roadmap
  phase, easy to add later with an existing Markdown-to-PDF tool if
  needed.
- **No retention policy.** `logs/audit.jsonl` grows forever; a real
  deployment would need rotation/retention rules this project doesn't
  attempt to prescribe.
