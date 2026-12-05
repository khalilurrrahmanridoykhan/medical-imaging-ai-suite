"""CLI entry point: run Grad-CAM for a modality that supports it.

Usage:
    python -m router.explain --input sample_xray.png --modality xray --out overlay.png
"""

import argparse
import base64
import json
import sys

from router.bootstrap import register_all
from router.registry import EXPLAIN_REGISTRY, available_explain_modalities


def main() -> None:
    register_all()
    parser = argparse.ArgumentParser(description="Run Grad-CAM for a modality that supports it.")
    parser.add_argument("--input", required=True, help="Path to the input file.")
    parser.add_argument("--modality", required=True, help="Which modality to explain.")
    parser.add_argument("--out", help="Optional path to save the heatmap overlay PNG.")
    args = parser.parse_args()

    if args.modality not in EXPLAIN_REGISTRY:
        available = available_explain_modalities() or ["none registered yet"]
        sys.exit(
            f"No Grad-CAM for modality '{args.modality}'. Available: {available} "
            "(CT and ECG need a different attribution method, see roadmap Phase 1)."
        )

    result = EXPLAIN_REGISTRY[args.modality](args.input)
    overlay_b64 = result.pop("heatmap_overlay_png_base64")
    if args.out:
        with open(args.out, "wb") as f:
            f.write(base64.b64decode(overlay_b64))
        result["overlay_saved_to"] = args.out
    else:
        result["heatmap_overlay_png_base64"] = overlay_b64
    print(json.dumps({"schema_version": "1.0", "modality": args.modality, **result}))


if __name__ == "__main__":
    main()
