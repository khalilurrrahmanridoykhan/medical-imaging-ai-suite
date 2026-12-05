"""CLI entry point: run lesion-mask segmentation for a modality that
supports it.

Usage:
    python -m router.localize --input sample_ultrasound.png --modality ultrasound --out mask.png
"""

import argparse
import base64
import json
import sys

from router.bootstrap import register_all
from router.registry import LOCALIZE_REGISTRY, available_localize_modalities


def main() -> None:
    register_all()
    parser = argparse.ArgumentParser(description="Run lesion segmentation for a modality that supports it.")
    parser.add_argument("--input", required=True, help="Path to the input file.")
    parser.add_argument("--modality", required=True, help="Which modality to localize.")
    parser.add_argument("--out", help="Optional path to save the mask overlay PNG.")
    args = parser.parse_args()

    if args.modality not in LOCALIZE_REGISTRY:
        available = available_localize_modalities() or ["none registered yet"]
        sys.exit(
            f"No localization model for modality '{args.modality}'. Available: {available} "
            "(see docs/LOCALIZATION_NOTES.md for which datasets have ground-truth masks)."
        )

    result = LOCALIZE_REGISTRY[args.modality](args.input)
    overlay_b64 = result.pop("mask_overlay_png_base64")
    if args.out:
        with open(args.out, "wb") as f:
            f.write(base64.b64decode(overlay_b64))
        result["overlay_saved_to"] = args.out
    else:
        result["mask_overlay_png_base64"] = overlay_b64
    print(json.dumps({"schema_version": "1.0", "modality": args.modality, **result}))


if __name__ == "__main__":
    main()
