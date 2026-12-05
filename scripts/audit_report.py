"""Phase 5 audit summary: aggregate logs/audit.jsonl (written by
backend/main.py on every predict/explain/localize/chat call) into
per-modality counts, review-needed rate, and error counts, then render
docs/AUDIT_SUMMARY.md.

Usage:
    python -m scripts.audit_report
"""

from collections import defaultdict
from pathlib import Path

from common.audit import read_events

ROOT = Path(__file__).resolve().parents[1]


def summarize() -> dict:
    events = read_events()
    by_modality: dict = defaultdict(lambda: defaultdict(int))
    consistency_rates: dict = defaultdict(list)
    for e in events:
        modality = e.get("modality") or "unknown"
        by_modality[modality][f"total_{e['event']}"] += 1
        if e.get("uncertainty_flag") == "review_needed":
            by_modality[modality]["review_needed"] += 1
        if e.get("error"):
            by_modality[modality]["errors"] += 1
        if e.get("event") == "chat" and e.get("numeric_consistency_rate") is not None:
            consistency_rates[modality].append(e["numeric_consistency_rate"])

    summary = {"total_events": len(events), "by_modality": {k: dict(v) for k, v in by_modality.items()}}
    summary["avg_numeric_consistency"] = {
        modality: sum(rates) / len(rates) for modality, rates in consistency_rates.items()
    }
    return summary


def render_markdown(summary: dict) -> str:
    lines = ["# Audit Summary", "", f"Total logged events: {summary['total_events']}", ""]
    if not summary["by_modality"]:
        lines.append(
            "No audit events recorded yet. Run the backend and make some "
            "predict/explain/localize/chat requests, then re-run this script."
        )
        return "\n".join(lines) + "\n"

    lines.append(
        "| Modality | Predictions | Review needed | Explain calls | Localize calls | "
        "Chat turns | Errors |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for modality, counts in sorted(summary["by_modality"].items()):
        lines.append(
            f"| {modality} | {counts.get('total_predict', 0)} | {counts.get('review_needed', 0)} | "
            f"{counts.get('total_explain', 0)} | {counts.get('total_localize', 0)} | "
            f"{counts.get('total_chat', 0)} | {counts.get('errors', 0)} |"
        )

    avg_consistency = summary.get("avg_numeric_consistency") or {}
    if avg_consistency:
        lines += [
            "",
            "Average numeric-claim consistency rate per modality (fraction of a chat "
            "answer's own numbers that trace back to the EVIDENCE it was given - see "
            "common/grounding_eval.py; a vacuous 1.0 for turns with no numeric claims):",
            "",
            "| Modality | Avg. numeric consistency | Chat turns scored |",
            "|---|---|---|",
        ]
        for modality, rate in sorted(avg_consistency.items()):
            scored = len(
                [1 for e in read_events(event="chat", modality=modality) if e.get("numeric_consistency_rate") is not None]
            )
            lines.append(f"| {modality} | {rate:.3f} | {scored} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    markdown = render_markdown(summarize())
    (ROOT / "docs" / "AUDIT_SUMMARY.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
