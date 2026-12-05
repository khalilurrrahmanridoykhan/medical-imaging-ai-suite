from common.grounding_eval import extract_numbers, numeric_consistency


def test_extract_numbers_normalizes_percentages():
    numbers = extract_numbers("Confidence is 93% (raw 0.93), threshold 0.979.")
    assert 0.93 in numbers
    assert 0.979 in numbers


def test_numeric_consistency_is_vacuous_with_no_numbers():
    result = numeric_consistency("This model is generally reliable.", "EVIDENCE: accuracy 0.849")

    assert result["total_claims"] == 0
    assert result["consistency_rate"] == 1.0


def test_numeric_consistency_flags_fabricated_numbers():
    evidence = "Overall test accuracy: 0.849 (95% CI 0.819-0.875). Calibrated confidence: 0.887."
    answer = "The model is about 99.9% accurate and extremely confident."

    result = numeric_consistency(answer, evidence)

    assert result["total_claims"] == 1
    assert result["supported_claims"] == 0
    assert result["consistency_rate"] == 0.0
    assert abs(result["unsupported_numbers"][0] - 0.999) < 1e-6


def test_numeric_consistency_accepts_matching_numbers_within_tolerance():
    evidence = "Raw confidence: 0.9615. Calibrated confidence: 0.8870."
    answer = "The raw confidence was about 96.15% and the calibrated confidence was 88.7%."

    result = numeric_consistency(answer, evidence)

    assert result["total_claims"] == 2
    assert result["supported_claims"] == 2
    assert result["consistency_rate"] == 1.0
    assert result["unsupported_numbers"] == []


def test_numeric_consistency_partial_match():
    evidence = "Raw confidence: 0.93."
    answer = "Confidence was 93% and specificity was 99.5%."

    result = numeric_consistency(answer, evidence)

    assert result["total_claims"] == 2
    assert result["supported_claims"] == 1
    assert result["consistency_rate"] == 0.5
