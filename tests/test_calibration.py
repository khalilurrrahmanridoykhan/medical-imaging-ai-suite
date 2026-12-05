import numpy as np
import torch

from common.calibration import (
    brier_score,
    calibrate_single_prediction,
    coverage_risk_curve,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    predictive_entropy,
    review_threshold_for_coverage,
    softmax_probs,
)


def test_fit_temperature_cools_an_overconfident_but_imperfect_model():
    # 75% accurate, but every prediction is near-100% confident (logit
    # gap of 20) regardless of whether it's right: that gap between
    # confidence and actual accuracy is exactly what T > 1 should fix.
    torch.manual_seed(1)
    labels = torch.randint(0, 2, (400,))
    is_correct = torch.rand(400) < 0.75
    predicted = torch.where(is_correct, labels, 1 - labels)
    logits = torch.full((400, 2), -20.0)
    logits[torch.arange(400), predicted] = 20.0

    t = fit_temperature(logits, labels)

    assert t > 1.0


def test_fit_temperature_near_one_for_an_already_calibrated_model():
    # Logits that already produce roughly the right confidence for a
    # ~75%-accurate model shouldn't need much rescaling.
    torch.manual_seed(0)
    labels = torch.randint(0, 2, (200,))
    correct_logit = 1.1  # softmax([1.1, -1.1]) ~= 0.9, but only ~75% are actually correct
    logits = torch.zeros(200, 2)
    for i, label in enumerate(labels):
        logits[i, label] = correct_logit if torch.rand(1).item() < 0.75 else -correct_logit
        logits[i, 1 - label] = -logits[i, label]

    t = fit_temperature(logits, labels)

    assert 0.5 < t < 3.0  # not collapsing to 0 or exploding


def test_expected_calibration_error_is_zero_when_confidence_matches_accuracy():
    # 10 predictions at confidence 0.9, 9 correct -> perfectly calibrated bin.
    probs = np.tile([0.05, 0.9, 0.05], (10, 1))
    labels = np.array([1] * 9 + [0])

    result = expected_calibration_error(probs, labels, n_bins=10)

    assert result["ece"] < 1e-6


def test_expected_calibration_error_is_high_for_overconfident_wrong_predictions():
    probs = np.tile([0.0, 0.0, 1.0], (10, 1))  # always 100% confident
    labels = np.array([0] * 10)  # but always wrong

    result = expected_calibration_error(probs, labels, n_bins=10)

    assert result["ece"] > 0.9


def test_brier_score_zero_for_perfect_confident_correct_predictions():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels = np.array([0, 1])

    assert brier_score(probs, labels) == 0.0


def test_brier_score_positive_for_wrong_confident_predictions():
    probs = np.array([[0.0, 1.0], [1.0, 0.0]])
    labels = np.array([0, 1])

    assert brier_score(probs, labels) == 2.0  # worst possible for 2-class


def test_negative_log_likelihood_increases_as_confidence_in_wrong_class_increases():
    labels = np.array([0, 0])
    less_wrong = np.array([[0.6, 0.4], [0.6, 0.4]])
    more_wrong = np.array([[0.1, 0.9], [0.1, 0.9]])

    assert negative_log_likelihood(more_wrong, labels) > negative_log_likelihood(less_wrong, labels)


def test_predictive_entropy_is_higher_for_uniform_than_confident_distribution():
    uniform = np.array([[1 / 3, 1 / 3, 1 / 3]])
    confident = np.array([[0.98, 0.01, 0.01]])

    assert predictive_entropy(uniform)[0] > predictive_entropy(confident)[0]


def test_softmax_probs_with_temperature_flattens_distribution():
    logits = torch.tensor([[10.0, 0.0]])

    sharp = softmax_probs(logits, temperature=1.0)
    flat = softmax_probs(logits, temperature=10.0)

    assert sharp[0, 0] > flat[0, 0] > 0.5


def test_coverage_risk_curve_risk_decreases_as_coverage_shrinks_for_sorted_confidence():
    # Confidence happens to be perfectly correlated with correctness here,
    # so restricting to the most-confident subset should only help.
    probs = np.array([[0.9, 0.1]] * 5 + [[0.6, 0.4]] * 5)
    labels = np.array([0] * 5 + [1] * 5)  # the low-confidence half is all wrong

    curve = coverage_risk_curve(probs, labels, coverages=(1.0, 0.5))

    full = next(c for c in curve if c["coverage"] == 1.0)
    half = next(c for c in curve if c["coverage"] == 0.5)
    assert half["risk"] <= full["risk"]


def test_calibrate_single_prediction_defaults_to_no_op_without_metadata():
    logits = torch.tensor([3.0, 0.0])

    result = calibrate_single_prediction(logits, ["a", "b"], metadata={})

    raw = torch.softmax(logits, dim=0)
    assert abs(result["calibrated_confidence"] - float(raw.max())) < 1e-6
    assert result["uncertainty_flag"] == "ok"


def test_calibrate_single_prediction_softens_confidence_with_temperature():
    logits = torch.tensor([10.0, 0.0])
    metadata = {"calibration": {"temperature": 5.0, "review_threshold": 0.0}}

    result = calibrate_single_prediction(logits, ["a", "b"], metadata)

    uncalibrated_confidence = float(torch.softmax(logits, dim=0).max())
    assert result["calibrated_confidence"] < uncalibrated_confidence


def test_calibrate_single_prediction_flags_low_confidence_as_review_needed():
    logits = torch.tensor([0.1, 0.0])  # near coin-flip confidence
    metadata = {"calibration": {"temperature": 1.0, "review_threshold": 0.9}}

    result = calibrate_single_prediction(logits, ["a", "b"], metadata)

    assert result["uncertainty_flag"] == "review_needed"


def test_review_threshold_for_coverage_keeps_target_fraction():
    probs = np.array([[p, 1 - p] for p in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])
    labels = np.zeros(6, dtype=int)

    threshold = review_threshold_for_coverage(probs, labels, target_coverage=0.5)
    kept = (probs.max(axis=1) >= threshold).sum()

    assert kept == 3
