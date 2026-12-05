# Medical Imaging AI Suite

A multi-modality medical image AI system: one model per imaging modality (X-Ray, CT, MRI,
Ultrasound, ECG), unified behind a single router. Feed it an image and say which modality
it is, and the matching model runs and returns a result.

## Disclaimer

Every model in this repo is trained on public research datasets for learning and portfolio
purposes only. **Nothing here is validated for clinical use, is a medical device, or should
ever be used for real patient diagnosis or treatment decisions.**

## What it does

| Modality | Task | Classes |
|---|---|---|
| X-Ray | Pneumonia detection | Normal, Pneumonia |
| CT | Lung nodule classification | Benign, Malignant |
| MRI | Brain tumor classification | Glioma, Meningioma, Pituitary, No tumor |
| Ultrasound | Breast lesion classification | Normal, Benign, Malignant |
| ECG | Arrhythmia classification | N (normal), S (supraventricular), V (ventricular), F (fusion), Q (unknown/paced) |

Each modality has its own dataset, model, training script, and inference module. A
router dispatches an input file to the right model and returns a plain prediction plus
confidence score.

## Repo layout

```
modalities/
  xray/        data.py, model.py, train.py, notebook.ipynb, infer.py
  ct/          same pattern
  mri/         same pattern
  ultrasound/  same pattern
  ecg/         same pattern (input is a waveform array, not an image)
router/
  registry.py  MODALITY_REGISTRY: name -> predict(input_path) -> dict
  predict.py   CLI: python -m router.predict --input <path> --modality <name>
weights/       downloaded at runtime from Hugging Face Hub, not committed here
tests/         unit tests for each infer.py's input/output contract
docs/
  DATASETS.md  dataset sources, licenses, citations
app/           Gradio demo app (Phase M7)
chat/          natural-language chat over a prediction, via a local LLM (Phase M8)
backend/       FastAPI wrapping predict + chat as HTTP endpoints, for the React frontend
frontend/      React (Vite) web UI: upload, pick modality, see prediction, then chat (Phase M9)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Four of the five datasets are hosted on Kaggle; downloading them requires a free Kaggle
account and API token (`~/.kaggle/kaggle.json`). The CT dataset (MedMNIST `NoduleMNIST3D`)
downloads automatically with no account needed.

## Training

`modalities/<name>/train.py` is the single source of truth for training. It picks the best
available device itself (CUDA, then Apple Silicon MPS, then CPU, see `common/device.py`),
so it runs either in Google Colab (free GPU) via the thin `notebook.ipynb` wrapper, or
directly as a local script, no notebook needed, on a machine with a capable GPU (an Apple
Silicon Mac included). After training, weights are uploaded to a public Hugging Face Hub
model repo and pulled down at inference time, keeping large binaries out of git.

## Model performance (so far)

| Modality | Test accuracy | Test AUROC | Notes |
|---|---|---|---|
| X-Ray (pneumonia) | 84.9% | 0.959 | Catches 387/390 pneumonia cases (99.2% sensitivity) but only 143/234 normal cases (61.1% specificity), flags over a third of healthy X-rays as pneumonia. Val accuracy during training was ~98%; this train/test gap is a known quirk of this specific Kaggle dataset (its test split comes from a different distribution than train/val), not a bug here. |
| CT (nodule) | 81.0% | 0.854 | Catches 43/64 malignant test cases (67% sensitivity), misses the rest. A small from-scratch 3D CNN on a tiny, imbalanced dataset. |
| MRI (brain tumor) | 95.1% | 0.990 | Strongest result so far. notumor and pituitary are 99%+ correct, meningioma 98%, but glioma is only 82.5% (330/400), mostly confused with meningioma or notumor. |
| Ultrasound (breast lesion) | 91.0% | 0.987 | Malignant is caught 21/21 (100%), but 3/14 normal cases are flagged as malignant (false alarms, the safer error direction, but still a real limitation on a very small 780-image dataset). |
| ECG (arrhythmia) | 86.9% | 0.977 | Per-class recall: N 85.9%, S 78.2%, V 87.8%, F 92.0%, Q 98.3%, reasonably balanced given the raw data is ~83% N and under 1% F. |

All of these are well short of clinical-grade performance, see the disclaimer. All five
modalities are now trained; see Status / Roadmap below for what's left (the router CLI
and the live demo).

## Usage

```bash
python -m router.predict --input sample_xray.png --modality xray
python -m router.predict --input sample_nodule_patch.npy --modality ct
```

Returns JSON: `{"schema_version": "1.0", "modality": "xray", "label": "Pneumonia", "confidence": 0.93,
"probabilities": {"NORMAL": 0.07, "PNEUMONIA": 0.93}, "model_version": "1.0.0"}`.

**CT input note:** the CT model expects a pre-cropped 28x28x28 nodule-candidate patch as a
`.npy` file (the same format NoduleMNIST3D uses), not an arbitrary whole CT scan or slice.
Extracting candidate patches from a full CT volume is a separate, much larger pipeline
that's out of scope here.

**ECG input note:** `--modality ecg` expects a `.npy` file containing a single pre-segmented
187-sample heartbeat waveform (the MIT-BIH/Kachuee preprocessing format), not a raw
multi-beat ECG strip, image, or signal file format. `python -m router.predict --input
sample_heartbeat.npy --modality ecg`.

**Note:** `infer.py` downloads trained weights from Hugging Face Hub on first use, unless a
copy already exists locally in `weights/` (how X-Ray and CT were tested here, trained
locally and copied straight into `weights/`). A modality with no local weights and nothing
uploaded to HF Hub yet will fail with a download error when you try to predict with it.

## Chat (natural-language, local LLM)

Instead of (or alongside) the raw JSON from `router.predict`, you can ask free-form
questions about a prediction in plain language, in whatever language you ask in:

```bash
python -m chat.cli --input sample_xray.png --modality xray
```

This runs the modality's model once, then starts an interactive loop. Example:

```
[xray] prediction: NORMAL (confidence 0.96)
Ask anything about this result. Type 'exit' to quit.

you> Is this normal? Explain simply.
assistant> This prediction says the image is NORMAL, with a confidence of 0.962...
```

**Requires a local LLM via [Ollama](https://ollama.com)**, no API key, no cost, nothing
leaves the machine:

```bash
brew install ollama
brew services start ollama
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5vl:7b       # used when a chat message includes an image
```

Text-only questions use the local `qwen2.5-coder:7b` model. When an image is attached in
the web chat, the local `qwen2.5vl:7b` vision model receives it along with the prompt;
image bytes stay on the local backend. The prediction chat still includes the classifier's
result and its documented limitations. You can set `OLLAMA_MODEL` and
`OLLAMA_VISION_MODEL` to use different locally available Ollama models.

## Web UI (local)

A React frontend backed by a small FastAPI server, so you can upload a file, pick a
modality, see the prediction, and chat about it in a browser instead of the CLI. Use the
plus button in the chat composer to attach a JPEG, PNG, or WebP image (up to 10 MB), add
an optional prompt, and send it to the local vision model. You can also start a general
image conversation without running a prediction first.

**Terminal 1, backend:**
```bash
source .venv/bin/activate
uvicorn backend.main:app --reload --port 8000
```

**Terminal 2, frontend:**
```bash
cd frontend
npm install   # first time only
npm run dev
```

Then open the URL Vite prints (usually `http://localhost:5173`). This runs entirely on
your own machine: the backend calls your locally trained models and your local Ollama LLM,
nothing is deployed publicly. Set `VITE_API_BASE` in `frontend/.env` (copy from
`.env.example`) if the backend isn't on the default `http://localhost:8000`.

## Gradio demo (public, predict only)

A Gradio app exposes just the prediction step (no chat) behind a file upload and a modality
dropdown, through the same `router.predict` used by the CLI and the web UI. Unlike the
React/FastAPI UI above, this needs no local setup to *view*: it is deployed publicly, so
anyone gets a link to try the five classifiers without installing anything or running a
local LLM.

**Live demo:** https://khalilurrahmanridoykhan--medical-imaging-ai-suite-ui.us-east.modal.run
(hosted on [Modal](https://modal.com), see below for why not Hugging Face Spaces).

Run it locally:
```bash
source .venv/bin/activate
pip install gradio
python app/app.py
```

### Hosting notes

Hugging Face Spaces was the original target for this (`app/app.py`), but as of this writing
Hugging Face requires a paid (PRO) plan to host any Gradio or Docker Space on compute;
only fully static (no Python) Spaces stay free. So the live demo above instead runs on
[Modal](https://modal.com)'s free Starter plan ($30/month compute credit, scales to zero
when idle) via `app/modal_app.py`, deployed with `modal deploy app/modal_app.py`.

Modal's app runs Gradio as a sticky-session `@modal.sessioned()` Server rather than a plain
`@modal.asgi_app()` function: Gradio's queue needs one continuously-running process per
client across two separate HTTP calls (`/queue/join` then `/queue/data`), and a plain ASGI
function can recycle its background queue task between those two calls on a different
container, producing a 404. The sticky session pins a client to one container for the
session's lifetime instead.

Model weights (~128MB total) are baked directly into the Modal image from the local
`weights/` directory rather than pulled from Hugging Face Hub at request time: the
`HF_REPO` path each `infer.py` falls back to (`khalilurrahmanridoykhan/medical-imaging-ai-suite-weights`)
is not actually a public model repo under this account, so a fresh container cannot
download from it. This only affects a from-scratch deployment with no local `weights/`
folder; the CLI and the local web UI above are unaffected since those weight files are
already present in this repo's `weights/` directory.

## Reliability roadmap

A longer-term research roadmap (explainability, localization, calibration, evidence-grounded
LLM chat) lives in [docs/Explainable_Reliability_Aware_Medical_AI_Roadmap_BN.docx](docs/Explainable_Reliability_Aware_Medical_AI_Roadmap_BN.docx)
(Bangla). Its Phase 0 (baseline freeze & reproducibility) is done: see
[docs/BASELINE_REPORT.md](docs/BASELINE_REPORT.md) for per-class precision/recall/specificity
and 95% confidence intervals on every model, derived straight from each model's saved confusion
matrix via `python -m scripts.baseline_report`. Each `train.py` now also seeds its run
(`common/provenance.seed_everything`) and records git commit, package versions, and a model
version into `metadata.json`; `predict()` additively returns `probabilities` and `model_version`
alongside `label`/`confidence`.

Phase 1 (visual explainability) is done for all five modalities: `explainability/grad_cam.py`
implements Grad-CAM for the three ResNet18 image modalities (X-Ray, MRI, Ultrasound), and
`explainability/integrated_gradients.py` implements Integrated Gradients for CT (3-D volume)
and ECG (1-D signal), which have no 2-D conv grid for Grad-CAM's hook. Both are exposed as
`explain(path)` in each modality's `infer.py`, `python -m router.explain`, and
`POST /api/explain` (the React chat UI's "Analyze" button next to an attached image calls
this, data-driven off `/api/health`'s `explain_modalities` list — no frontend change was
needed to add CT/ECG). See [docs/EXPLAINABILITY_NOTES.md](docs/EXPLAINABILITY_NOTES.md) for
a qualitative review on real test samples, including real findings worth flagging: the
X-Ray model's heatmaps landed on non-lung regions in both samples reviewed, and a real CT
malignant test sample was both misclassified (as benign, at 100% raw confidence) *and*
mis-attributed (the Integrated Gradients map missed the visible nodule) — while MRI,
Ultrasound, and ECG localized/attributed sensibly on the samples reviewed.

Phase 2 (anatomical localization/segmentation) is done for ultrasound only — the only one
of the five datasets used here that ships ground-truth lesion masks (BUSI); see
[docs/LOCALIZATION_NOTES.md](docs/LOCALIZATION_NOTES.md) for the full annotation matrix
across all five datasets and why the other four don't get a Phase 2 model yet.
`localization/ultrasound_unet/` trains a small U-Net on BUSI's benign/malignant lesion
masks (test set: Dice 0.722, IoU 0.632), exposed as `segment(path)`,
`python -m router.localize`, `POST /api/localize`, and the same "Analyze" button in the
chat UI. Qualitative review on real held-out samples found a concrete failure mode worth
tracking: on a benign sample the model fully found the real lesion but also hallucinated a
second, spurious region elsewhere — a different problem than "missed it."

Phase 3 (calibration/uncertainty) is done for all five classifiers: `common/calibration.py`
fits per-model temperature scaling on each validation split (never on test) and reports
ECE/Brier/NLL before/after plus a coverage-risk (selective prediction) curve, via
`python -m scripts.calibration_report` — see
[docs/CALIBRATION_REPORT.md](docs/CALIBRATION_REPORT.md). `predict()` now additionally
returns `calibrated_confidence` and `uncertainty_flag` (`"review_needed"` below each model's
90%-coverage validation threshold), surfaced as a warning banner in the chat UI and passed
to the chat LLM's system prompt. **Important finding, not papered over:** a single global
temperature cannot fix a class-specific problem — X-Ray's NORMAL class (the suite's weakest
spot) and MRI's glioma class stay almost exactly as overconfident after calibration as
before, confirmed live (a real NORMAL test X-ray still gets flagged `review_needed` at 96%
raw confidence). CT's calibration fix also made its own flagged class (malignant) slightly
*more* overconfident even as the model's overall ECE improved — a concrete example of why a
model-wide calibration number can hide a regression in the subgroup that matters most.

Phase 4 (evidence-grounded LLM chat) is done: `common/evidence.py` builds the chat LLM's
system prompt entirely from real, machine-read evidence instead of hand-typed prose — each
modality's real test accuracy/AUROC/per-class precision-recall-specificity and calibration
(straight from `weights/<name>_metadata.json`), the current prediction's full probability
distribution and calibrated confidence/uncertainty flag, and — when the user has run the
"Analyze" button's Grad-CAM/U-Net steps — the Grad-CAM target class and U-Net lesion-area
fraction for that same session. `ChatSession.attach_explain()`/`attach_localize()` fold those
results into an already-open chat session's evidence (`POST /api/explain` and
`POST /api/localize` now accept the `session_id` `/api/predict` returned), and the system
prompt explicitly instructs the model to ground every claim in that evidence or say it
doesn't know, rather than guess. See [docs/EVIDENCE_GROUNDING_NOTES.md](docs/EVIDENCE_GROUNDING_NOTES.md)
for the exact system prompt this produces on a real prediction, verified in-process against
the real FastAPI app.

Phase 5 (integration/audit/report) is done, completing the roadmap. `common/audit.py` logs
every predict/explain/localize/chat call to `logs/audit.jsonl` — a UTC timestamp, the event,
and a SHA-256 fingerprint of the uploaded file, never the raw image — and
`python -m scripts.audit_report` aggregates it into `docs/AUDIT_SUMMARY.md` (per-modality
counts, review-needed rate, errors). `common/report.py` builds a shareable per-prediction
case report, reusing Phase 4's own evidence-formatting functions so the report and the chat
LLM never tell two different stories about one result; `GET /api/report/{session_id}`
serves it and the chat UI's new "Download case report" button saves it as Markdown, with
the real Grad-CAM/U-Net overlay images embedded when that session ran them. This phase also
fixed a real integration bug found while building it: `/api/explain`/`/api/localize` were
popping the heatmap/mask image off the result *before* handing it to the chat session, so
the session's stored image was always `None` — fixed by attaching first. See
[docs/AUDIT_AND_REPORTING_NOTES.md](docs/AUDIT_AND_REPORTING_NOTES.md) for a real audit log
and case report produced by an actual end-to-end run.

The roadmap's own Phase 5 "Definition of Done" also asks for latency/memory/failure-handling
testing, ablation studies, model cards, and a final consolidated report — added as a
follow-up pass: `python -m scripts.benchmark` measures real single-input latency per
modality (all five predict in well under 50 ms on an Apple M2; see
[docs/PERFORMANCE_BENCHMARK.md](docs/PERFORMANCE_BENCHMARK.md)); `tests/test_robustness.py`
exercises corrupted input, missing/invalid modality, and other failure paths against the
real FastAPI app; `python -m scripts.model_cards` generates
[docs/model_cards/](docs/model_cards/) directly from each model's own metadata; and
[docs/ABLATION_STUDIES.md](docs/ABLATION_STUDIES.md) reports what each added capability
(Grad-CAM, calibration, evidence-grounded chat) actually changes versus baseline — honestly,
including where it doesn't help (MRI's ECE got very slightly worse after calibration).
[docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md) consolidates methods, datasets, splits,
metrics with confidence intervals, error analysis, and reproducibility artifacts across all
six phases into one document, as the roadmap's closing deliverable asks for.

A final follow-up pass closed out the remaining roadmap items: CT and ECG now have Grad-CAM's
counterpart too (`explainability/integrated_gradients.py`, Phase 1 above); `common/grounding_eval.py`
automates part of the "evidence consistency / unsupported-claim rate" metric the roadmap asks
for by scoring whether a chat answer's own numbers trace back to the evidence it was given,
logged per chat turn to the audit trail and aggregated by `scripts.audit_report`; and
[docs/LLM_REVIEW_RUBRIC.md](docs/LLM_REVIEW_RUBRIC.md) gives the human-review half of that
same metrics row (not yet run against a real transcript — no Ollama model is pulled in this
development environment). X-Ray/CT bounding-box localization via VinDr-CXR was assessed and
explicitly deferred rather than attempted partially — see
[docs/LOCALIZATION_NOTES.md](docs/LOCALIZATION_NOTES.md) for why. `paper/paper.tex` was
updated to document all of the above (new methodology, results tables, honest findings, and
an explicit publication-readiness assessment) and recompiles cleanly with `tectonic paper.tex`.

## Status / Roadmap

- [x] M0: Repo scaffold, LICENSE, README, GitHub setup
- [x] M1: X-Ray (pneumonia detection), trained locally on an Apple M2 (MPS)
- [x] M2: CT (lung nodule classification), trained locally on an Apple M2 (MPS)
- [x] M3: MRI (brain tumor classification), trained locally on an Apple M2 (MPS)
- [x] M4: Ultrasound (breast lesion classification), trained locally on an Apple M2 (MPS)
- [x] M5: ECG (arrhythmia classification), trained locally on an Apple M2 (MPS)
- [ ] M6: Unified router + CLI (basic routing already works; auto modality-detection is the remaining stretch goal)
- [x] M7: Gradio demo (`app/app.py`), deployable free on Hugging Face Spaces
- [x] M8: Natural-language chat over a prediction, via a local LLM (Ollama, no API key/cost)
- [x] M9: React + FastAPI web UI, local only (predict + chat in a browser)

## Datasets and licenses

See [docs/DATASETS.md](docs/DATASETS.md) for the exact source, license, and citation for
each dataset used.

## License

Apache License 2.0, see [LICENSE](LICENSE). Dataset licenses are separate and documented
in [docs/DATASETS.md](docs/DATASETS.md); trained model weights inherit the license terms
of their training data where applicable.
