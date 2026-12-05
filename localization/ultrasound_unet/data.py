"""BUSI lesion-mask loading for the ultrasound segmentation baseline.

Reuses the same downloaded BUSI folder as modalities/ultrasound (no
second download). Only benign and malignant images carry a real lesion
to segment; normal images ship an all-zero mask (nothing there to
find), so they are excluded from this segmentation task rather than
trained against as "predict an empty mask" (see docs/LOCALIZATION_NOTES.md).

Some images have more than one mask file (multifocal lesions, e.g.
"benign (100)_mask.png" and "benign (100)_mask_1.png"); these are
unioned into one binary mask per image.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from modalities.ultrasound.data import download  # noqa: F401 (re-exported for convenience)

CLASSES = ["benign", "malignant"]


def list_samples(image_root: Path, classes=CLASSES) -> list:
    """Returns [{"image": Path, "masks": [Path, ...], "label": str}, ...],
    skipping any image that has no mask file at all."""
    samples = []
    for cls in classes:
        cls_dir = image_root / cls
        for img_path in sorted(cls_dir.glob("*.png")):
            if "_mask" in img_path.stem:
                continue
            mask_paths = sorted(cls_dir.glob(f"{img_path.stem}_mask*.png"))
            if not mask_paths:
                continue
            samples.append({"image": img_path, "masks": mask_paths, "label": cls})
    return samples


def load_union_mask(mask_paths: list) -> Image.Image:
    """Logical-OR every mask file for one image into a single binary
    (mode "L", values 0/255) PIL mask."""
    union = None
    for path in mask_paths:
        arr = np.array(Image.open(path).convert("L")) > 0
        union = arr if union is None else (union | arr)
    return Image.fromarray((union * 255).astype("uint8"), mode="L")
