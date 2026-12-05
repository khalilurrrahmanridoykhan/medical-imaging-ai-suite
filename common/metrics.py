"""Derive per-class metrics and confidence intervals from a confusion
matrix alone, so Phase 0 baseline reporting never needs to re-run
inference: the confusion matrix each train.py already saves is a
sufficient, reproducible source for everything computed here.
"""

import math


def per_class_metrics(confusion_matrix: list, classes: list) -> dict:
    """confusion_matrix[i][j] = count of true class i predicted as class j.
    Returns {class_name: {precision, recall, specificity, f1, support}}
    plus a "macro" entry averaging each metric across classes."""
    n = len(classes)
    totals = sum(sum(row) for row in confusion_matrix)
    per_class = {}
    for i, name in enumerate(classes):
        tp = confusion_matrix[i][i]
        fn = sum(confusion_matrix[i]) - tp
        fp = sum(confusion_matrix[r][i] for r in range(n)) - tp
        tn = totals - tp - fn - fp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0  # sensitivity
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
            "support": tp + fn,
        }
    per_class["macro"] = {
        metric: sum(per_class[c][metric] for c in classes) / n
        for metric in ("precision", "recall", "specificity", "f1")
    }
    per_class["macro"]["support"] = totals
    return per_class


def wilson_ci(successes: int, n: int, z: float = 1.96) -> dict:
    """Wilson score interval for a binomial proportion (e.g. accuracy over
    n test examples). Preferred over the normal approximation for the
    small-n, high-accuracy regime these datasets' test sets fall into."""
    if n == 0:
        return {"low": 0.0, "high": 0.0}
    p = successes / n
    denom = 1 + z**2 / n
    centre = p + z**2 / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return {"low": (centre - margin) / denom, "high": (centre + margin) / denom}


def accuracy_ci_from_confusion(confusion_matrix: list) -> dict:
    n = sum(sum(row) for row in confusion_matrix)
    correct = sum(confusion_matrix[i][i] for i in range(len(confusion_matrix)))
    ci = wilson_ci(correct, n)
    ci["n"] = n
    ci["accuracy"] = correct / n if n else 0.0
    return ci
