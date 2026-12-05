"""A lightweight, automatable check for whether a chat answer's numeric
claims are actually traceable to the EVIDENCE block it was given
(roadmap's "LLM explanation" metrics row: evidence consistency /
unsupported-claim rate). This is not a substitute for human review or
semantic fact-checking - see docs/LLM_REVIEW_RUBRIC.md for the rubric a
human reviewer should use on top of this.

What this catches: a number quoted in the answer that does not appear
anywhere in the evidence it was given - a strong signal of a fabricated
statistic. What this does NOT catch: a prose claim with no number
("this model is very reliable") or a number that is technically present
in the evidence but attached to the wrong fact (misattribution, e.g.
quoting the review threshold as if it were the confidence) - those need
semantic or human review, regex can't tell.
"""

import re

_NUMBER_RE = re.compile(r"-?\d+\.?\d*%?")


def extract_numbers(text: str) -> list:
    """Pull every numeric token out of text, normalizing percentages to
    a 0-1 fraction so "93%" and "0.93" are directly comparable."""
    numbers = []
    for raw in _NUMBER_RE.findall(text):
        if not raw or raw in {"-", "."}:
            continue
        is_percent = raw.endswith("%")
        value_str = raw.rstrip("%")
        try:
            value = float(value_str)
        except ValueError:
            continue
        if is_percent:
            value /= 100.0
        numbers.append(value)
    return numbers


def numeric_consistency(answer: str, evidence_block: str, tolerance: float = 0.005) -> dict:
    """What fraction of the numeric claims in `answer` are within
    `tolerance` of some number that actually appears in `evidence_block`
    (after the same percent normalization). A turn with no numeric
    claims at all is vacuously consistent (nothing to check), reported
    as consistency_rate=1.0 with total_claims=0 so callers can tell the
    two cases apart."""
    answer_numbers = extract_numbers(answer)
    evidence_numbers = extract_numbers(evidence_block)

    if not answer_numbers:
        return {
            "total_claims": 0,
            "supported_claims": 0,
            "unsupported_numbers": [],
            "consistency_rate": 1.0,
        }

    unsupported = []
    supported = 0
    for value in answer_numbers:
        if any(abs(value - ev) <= tolerance for ev in evidence_numbers):
            supported += 1
        else:
            unsupported.append(value)

    return {
        "total_claims": len(answer_numbers),
        "supported_claims": supported,
        "unsupported_numbers": unsupported,
        "consistency_rate": supported / len(answer_numbers),
    }
