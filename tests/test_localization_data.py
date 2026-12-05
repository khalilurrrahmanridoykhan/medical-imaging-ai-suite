import numpy as np
from PIL import Image

from localization.ultrasound_unet.data import list_samples, load_union_mask


def _write_mask(path, region):
    arr = np.zeros((8, 8), dtype="uint8")
    arr[region] = 255
    Image.fromarray(arr, mode="L").save(path)


def test_load_union_mask_combines_multiple_mask_files(tmp_path):
    mask1 = tmp_path / "sample_mask.png"
    mask2 = tmp_path / "sample_mask_1.png"
    _write_mask(mask1, np.s_[0:2, 0:2])
    _write_mask(mask2, np.s_[6:8, 6:8])

    union = load_union_mask([mask1, mask2])
    arr = np.array(union) > 0

    assert arr[0:2, 0:2].all()
    assert arr[6:8, 6:8].all()
    assert not arr[3:5, 3:5].any()


def test_list_samples_skips_images_without_a_mask_and_pairs_multifocal_masks(tmp_path):
    benign_dir = tmp_path / "benign"
    benign_dir.mkdir()
    Image.new("RGB", (8, 8)).save(benign_dir / "benign (1).png")
    _write_mask(benign_dir / "benign (1)_mask.png", np.s_[0:2, 0:2])
    _write_mask(benign_dir / "benign (1)_mask_1.png", np.s_[6:8, 6:8])
    # No mask file at all for this one: should be skipped.
    Image.new("RGB", (8, 8)).save(benign_dir / "benign (2).png")

    malignant_dir = tmp_path / "malignant"
    malignant_dir.mkdir()

    samples = list_samples(tmp_path, classes=["benign", "malignant"])

    assert len(samples) == 1
    assert samples[0]["label"] == "benign"
    assert len(samples[0]["masks"]) == 2
