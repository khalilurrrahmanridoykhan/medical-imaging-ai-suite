import numpy as np

from common.metrics import (
    accuracy_ci_from_confusion,
    mean_segmentation_metrics,
    per_class_metrics,
    segmentation_metrics,
    wilson_ci,
)


def test_per_class_metrics_binary():
    # 90 true-negatives, 10 true-positives, 5 false-positives, 5 false-negatives.
    cm = [[90, 5], [5, 10]]
    result = per_class_metrics(cm, ["negative", "positive"])

    assert result["positive"]["precision"] == 10 / 15
    assert result["positive"]["recall"] == 10 / 15
    assert result["negative"]["specificity"] == 10 / 15
    assert result["positive"]["support"] == 15
    assert result["macro"]["support"] == 110


def test_per_class_metrics_perfect_classifier_has_no_div_by_zero():
    cm = [[10, 0], [0, 10]]
    result = per_class_metrics(cm, ["a", "b"])

    assert result["a"]["precision"] == 1.0
    assert result["a"]["recall"] == 1.0
    assert result["a"]["f1"] == 1.0


def test_wilson_ci_bounds_contain_point_estimate():
    ci = wilson_ci(95, 100)

    assert ci["low"] < 0.95 < ci["high"]
    assert 0.0 <= ci["low"] and ci["high"] <= 1.0


def test_wilson_ci_handles_empty_sample():
    assert wilson_ci(0, 0) == {"low": 0.0, "high": 0.0}


def test_accuracy_ci_from_confusion_matches_diagonal_sum():
    cm = [[8, 2], [1, 9]]
    ci = accuracy_ci_from_confusion(cm)

    assert ci["n"] == 20
    assert ci["accuracy"] == 17 / 20
    assert ci["low"] < ci["accuracy"] < ci["high"]


def test_segmentation_metrics_perfect_overlap():
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True

    result = segmentation_metrics(mask, mask)

    assert result["dice"] == 1.0
    assert result["iou"] == 1.0
    assert result["sensitivity"] == 1.0
    assert result["specificity"] == 1.0


def test_segmentation_metrics_no_overlap():
    pred = np.zeros((4, 4), dtype=bool)
    pred[0, 0] = True
    true = np.zeros((4, 4), dtype=bool)
    true[3, 3] = True

    result = segmentation_metrics(pred, true)

    assert result["dice"] == 0.0
    assert result["iou"] == 0.0
    assert result["sensitivity"] == 0.0


def test_segmentation_metrics_both_empty_scores_as_correct():
    empty = np.zeros((4, 4), dtype=bool)

    result = segmentation_metrics(empty, empty)

    assert result["dice"] == 1.0
    assert result["iou"] == 1.0


def test_mean_segmentation_metrics_averages_and_counts():
    per_image = [
        {"dice": 1.0, "iou": 1.0, "sensitivity": 1.0, "specificity": 1.0},
        {"dice": 0.0, "iou": 0.0, "sensitivity": 0.0, "specificity": 1.0},
    ]

    result = mean_segmentation_metrics(per_image)

    assert result["dice"] == 0.5
    assert result["specificity"] == 1.0
    assert result["n"] == 2


def test_mean_segmentation_metrics_empty_list():
    result = mean_segmentation_metrics([])

    assert result["n"] == 0
    assert result["dice"] == 0.0
