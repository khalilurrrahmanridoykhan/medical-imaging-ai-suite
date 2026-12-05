"""Registry mapping modality names to their predict() and explain()
functions.

Each modality module exposes predict(input_path: str) -> dict with the
contract {"label": str, "confidence": float, ...}. Entries are added
here as each modality's model lands (see README roadmap, phases M1-M5).

A modality additionally appears in EXPLAIN_REGISTRY once it has a visual
attribution method wired up (Phase 1 of the reliability roadmap): Grad-CAM
for the three ResNet18 image modalities so far. CT (3-D volume) and ECG
(1-D signal) are deliberately absent until they get their own attribution
method instead of a forced, inapplicable Grad-CAM.

A modality appears in LOCALIZE_REGISTRY once it has a lesion-mask/bbox
localization model (Phase 2): ultrasound's BUSI U-Net so far, since BUSI
is the only one of the five datasets that ships ground-truth masks (see
docs/LOCALIZATION_NOTES.md for the full dataset annotation matrix).
"""

from typing import Callable, Dict, List

MODALITY_REGISTRY: Dict[str, Callable[[str], dict]] = {}
EXPLAIN_REGISTRY: Dict[str, Callable[[str], dict]] = {}
LOCALIZE_REGISTRY: Dict[str, Callable[[str], dict]] = {}


def register(name: str, predict_fn: Callable[[str], dict]) -> None:
    MODALITY_REGISTRY[name] = predict_fn


def register_explain(name: str, explain_fn: Callable[[str], dict]) -> None:
    EXPLAIN_REGISTRY[name] = explain_fn


def register_localize(name: str, localize_fn: Callable[[str], dict]) -> None:
    LOCALIZE_REGISTRY[name] = localize_fn


def available_modalities() -> List[str]:
    return sorted(MODALITY_REGISTRY)


def available_explain_modalities() -> List[str]:
    return sorted(EXPLAIN_REGISTRY)


def available_localize_modalities() -> List[str]:
    return sorted(LOCALIZE_REGISTRY)
