"""Temperature scaling and calibration/uncertainty metrics (Phase 3).

Operates on raw logits (pre-softmax model output) and integer labels,
numpy/torch only — no modality-specific code, so one implementation
serves all five models. See scripts/calibration_report.py for how each
modality's val/test logits are collected and these functions applied.
"""

import numpy as np
import torch


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200) -> float:
    """Single scalar T minimizing NLL of softmax(logits / T) on
    (logits, labels) — fit on a VALIDATION set, never on test (Guo et
    al., "On Calibration of Modern Neural Networks," ICML 2017)."""
    logits = logits.detach()
    labels = labels.detach()
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.05, max_iter=max_iter)
    criterion = torch.nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        t = torch.exp(log_t)
        loss = criterion(logits / t, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).item())


def softmax_probs(logits: torch.Tensor, temperature: float = 1.0) -> np.ndarray:
    return torch.softmax(logits / temperature, dim=1).numpy()


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    """ECE: the weighted-average gap between confidence and accuracy
    across confidence bins. Also returns the per-bin reliability-diagram
    data (count, mean confidence, mean accuracy) for the report."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    n = len(labels)
    ece = 0.0
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (
            (confidences >= lo) & (confidences <= hi)
        )
        count = int(mask.sum())
        if count == 0:
            continue
        bin_conf = float(confidences[mask].mean())
        bin_acc = float(accuracies[mask].mean())
        ece += (count / n) * abs(bin_acc - bin_conf)
        bins.append({"range": [float(lo), float(hi)], "count": count, "confidence": bin_conf, "accuracy": bin_acc})
    return {"ece": float(ece), "bins": bins}


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multiclass Brier score: mean squared error between predicted
    probabilities and the one-hot true label, summed over classes."""
    n, k = probs.shape
    onehot = np.zeros((n, k))
    onehot[np.arange(n), labels] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    true_class_probs = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(true_class_probs, eps, 1.0))))


def predictive_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy of each row's class distribution — a model-
    agnostic uncertainty baseline (roadmap's starting point before
    ensembles/MC Dropout)."""
    return -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=1)


def coverage_risk_curve(probs: np.ndarray, labels: np.ndarray, coverages=(1.0, 0.95, 0.9, 0.8, 0.7, 0.5)) -> list:
    """Selective-prediction curve: if only the most-confident `coverage`
    fraction of predictions were accepted (rest sent for manual review),
    what error rate ("risk") would the accepted ones have?"""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = predictions == labels
    order = np.argsort(-confidences)
    sorted_correct = correct[order]
    sorted_conf = confidences[order]
    n = len(labels)
    results = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        risk = 1 - sorted_correct[:k].mean()
        results.append(
            {
                "coverage": cov,
                "risk": float(risk),
                "confidence_threshold": float(sorted_conf[k - 1]),
                "n": int(k),
            }
        )
    return results


def collect_logits(model, loader, device) -> tuple:
    """Run a trained model over a DataLoader with no gradient/augmentation
    and return (logits, labels) as concatenated CPU tensors — the raw
    material every function above operates on."""
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(inputs.to(device))
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def calibrate_single_prediction(logits: torch.Tensor, classes: list, metadata: dict) -> dict:
    """Apply a model's stored Phase 3 calibration (if any) to one sample's
    raw logits. Used by each modality's predict(). Falls back to
    temperature=1.0 (no-op) and a threshold of 0.0 (never flagged) when
    metadata has no "calibration" key yet (e.g. weights trained/downloaded
    before scripts.calibration_report was run) — additive, not breaking."""
    calibration = metadata.get("calibration", {})
    temperature = calibration.get("temperature", 1.0)
    review_threshold = calibration.get("review_threshold", 0.0)

    probs = torch.softmax(logits / temperature, dim=0)
    idx = int(probs.argmax())
    confidence = float(probs[idx])
    return {
        "calibrated_confidence": confidence,
        "calibrated_probabilities": dict(zip(classes, (float(p) for p in probs))),
        "uncertainty_flag": "review_needed" if confidence < review_threshold else "ok",
    }


def review_threshold_for_coverage(probs: np.ndarray, labels: np.ndarray, target_coverage: float = 0.9) -> float:
    """The confidence cutoff below which a prediction should be flagged
    "review needed", chosen on a validation set so that keeping only
    predictions at or above it retains `target_coverage` of samples."""
    confidences = np.sort(probs.max(axis=1))[::-1]
    k = max(1, int(round(target_coverage * len(confidences))))
    return float(confidences[k - 1])
