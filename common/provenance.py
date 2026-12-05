"""Capture the run-time facts Phase 0 reproducibility needs: the exact
code version, seed, and dependency versions a training run used. Call
record() once near the end of each modality's train.py and merge its
output into metadata.json.
"""

import subprocess
import sys
from datetime import datetime, timezone

SEED = 42  # used for every train/val/test split and torch's global RNG


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def _package_versions() -> dict:
    versions = {"python": sys.version.split()[0]}
    for pkg in ("torch", "torchvision", "numpy", "sklearn"):
        try:
            versions[pkg] = __import__(pkg).__version__
        except Exception:
            pass
    return versions


def record(seed: int = SEED) -> dict:
    return {
        "schema_version": "1.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "git_commit": _git_commit(),
        "package_versions": _package_versions(),
    }


def seed_everything(seed: int = SEED) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
