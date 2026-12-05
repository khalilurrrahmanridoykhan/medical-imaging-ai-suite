import numpy as np

from scripts.benchmark import _sample_path, render_markdown


def test_sample_path_returns_real_image_for_image_modalities():
    path = _sample_path("xray", tmp_dir=None)
    assert path.endswith((".jpeg", ".jpg", ".png"))


def test_sample_path_generates_correctly_shaped_npy_for_ct(tmp_path):
    path = _sample_path("ct", tmp_dir=tmp_path)
    array = np.load(path)
    assert array.shape == (1, 28, 28, 28)


def test_sample_path_generates_correctly_shaped_npy_for_ecg(tmp_path):
    path = _sample_path("ecg", tmp_dir=tmp_path)
    array = np.load(path)
    assert array.shape == (187,)


def test_render_markdown_includes_table_for_each_modality():
    results = {
        "xray": {
            "runs": 5,
            "mean_ms": 10.0,
            "median_ms": 9.5,
            "p95_ms": 12.0,
            "max_ms": 13.0,
            "peak_rss_mb_after": 300.0,
        }
    }

    markdown = render_markdown(results)

    assert "# Performance Benchmark" in markdown
    assert "xray" in markdown
    assert "10.0" in markdown
