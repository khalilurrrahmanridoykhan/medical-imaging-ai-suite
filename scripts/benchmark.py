"""Phase 5 system-engineering benchmark: real wall-clock latency (mean,
median, p95, max) for each modality's predict(), using each model's own
already-trained local weights, loaded the same way backend/main.py would
(no mocking). Also reports the process's peak resident memory after each
modality has run, for a rough read on memory growth as models load.

CT and ECG take a single pre-cropped .npy patch, not an image file (see
their infer.py docstrings). This repo doesn't ship a loose sample of
that exact shape, so a correctly-shaped random array is used for these
two instead - latency depends on the compute graph and tensor shape, not
the pixel values, so this does not bias a *timing* measurement. It would
bias an *accuracy* measurement, which this script does not make.

Usage:
    python -m scripts.benchmark [--runs 20]
"""

import argparse
import resource
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SAMPLES = {
    "xray": ROOT / "modalities/xray/data/chest_xray/val/PNEUMONIA/person1950_bacteria_4881.jpeg",
    "mri": ROOT / "modalities/mri/data/Testing/pituitary/Te-pi_335.jpg",
    "ultrasound": ROOT / "modalities/ultrasound/data/Dataset_BUSI_with_GT/malignant/malignant (206).png",
}


def _predict_fn(modality: str):
    if modality == "xray":
        from modalities.xray.infer import predict
    elif modality == "ct":
        from modalities.ct.infer import predict
    elif modality == "mri":
        from modalities.mri.infer import predict
    elif modality == "ultrasound":
        from modalities.ultrasound.infer import predict
    elif modality == "ecg":
        from modalities.ecg.infer import predict
    else:
        raise ValueError(modality)
    return predict


def _sample_path(modality: str, tmp_dir: Path) -> str:
    if modality in SAMPLES:
        return str(SAMPLES[modality])
    if modality == "ct":
        path = tmp_dir / "ct_sample.npy"
        np.save(path, np.random.randint(0, 255, size=(1, 28, 28, 28), dtype=np.uint8))
        return str(path)
    if modality == "ecg":
        path = tmp_dir / "ecg_sample.npy"
        np.save(path, np.random.rand(187).astype("float32"))
        return str(path)
    raise ValueError(modality)


def benchmark_modality(modality: str, runs: int, tmp_dir: Path) -> dict:
    predict = _predict_fn(modality)
    sample = _sample_path(modality, tmp_dir)

    predict(sample)  # warm-up: loads weights once, excluded from timing

    latencies = []
    for _ in range(runs):
        start = time.perf_counter()
        predict(sample)
        latencies.append(time.perf_counter() - start)

    latencies_ms = sorted(latency * 1000 for latency in latencies)
    peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "runs": runs,
        "mean_ms": statistics.mean(latencies_ms),
        "median_ms": statistics.median(latencies_ms),
        "p95_ms": latencies_ms[int(0.95 * (runs - 1))],
        "max_ms": latencies_ms[-1],
        # macOS reports ru_maxrss in bytes; Linux reports it in KB. This
        # suite is developed and run on macOS (Apple M2); adjust the
        # divisor if running this on Linux.
        "peak_rss_mb_after": peak_rss_bytes / (1024 * 1024),
    }


def render_markdown(results: dict) -> str:
    lines = [
        "# Performance Benchmark",
        "",
        "Real single-input inference latency, measured on this machine (Apple M2, MPS "
        "when available) using each modality's own already-trained local weights, loaded "
        "the same way `backend/main.py` would - no mocked models or synthetic timings.",
        "",
        "X-Ray/MRI/Ultrasound use a real test-set image. CT and ECG use a "
        "correctly-shaped synthetic input in place of a real `.npy` patch - see this "
        "script's docstring for why that doesn't bias a latency measurement.",
        "",
        "`peak_rss_mb_after` is the process's peak resident memory *so far*, measured "
        "right after that modality's runs - it is cumulative across the whole benchmark "
        "run (models loaded earlier are still in memory), not this modality's memory in "
        "isolation.",
        "",
        "| Modality | Runs | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) | Peak RSS so far (MB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for modality, r in results.items():
        lines.append(
            f"| {modality} | {r['runs']} | {r['mean_ms']:.1f} | {r['median_ms']:.1f} | "
            f"{r['p95_ms']:.1f} | {r['max_ms']:.1f} | {r['peak_rss_mb_after']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for modality in ["xray", "ct", "mri", "ultrasound", "ecg"]:
            print(f"Benchmarking {modality}...")
            results[modality] = benchmark_modality(modality, args.runs, tmp_dir)

    markdown = render_markdown(results)
    (ROOT / "docs" / "PERFORMANCE_BENCHMARK.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
