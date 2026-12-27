"""Score audit reports against the planted-bug manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lorelint.models import Conflict, RunReport


def load_ground_truth(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data["bugs"])


def _prediction_text(conflict: Conflict) -> str:
    parts = [conflict.summary, conflict.suggestion, conflict.category]
    for evidence in conflict.evidence:
        parts.append(evidence.path)
        parts.append(evidence.quote)
    return "\n".join(parts)


def matches(conflict: Conflict, bug: dict[str, Any]) -> bool:
    if conflict.category != bug["category"]:
        return False
    text = _prediction_text(conflict)
    keywords = [str(k) for k in bug.get("keywords") or []]
    if not keywords or not all(keyword in text for keyword in keywords):
        return False
    cited = set(conflict.cited_paths())
    involved = set(bug.get("files") or [])
    if cited and involved and cited.isdisjoint(involved):
        return False
    return True


def score_conflicts(conflicts: list[Conflict], bugs: list[dict[str, Any]]) -> dict[str, Any]:
    unmatched_bugs = list(bugs)
    true_positive = 0
    matched_ids: list[str] = []
    false_positive = 0
    for conflict in conflicts:
        hit = next((bug for bug in unmatched_bugs if matches(conflict, bug)), None)
        if hit is None:
            false_positive += 1
            continue
        unmatched_bugs.remove(hit)
        true_positive += 1
        matched_ids.append(hit["id"])
    false_negative = len(unmatched_bugs)
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "matched_ids": matched_ids,
        "missed_ids": [bug["id"] for bug in unmatched_bugs],
    }


def score_report(report: RunReport, bugs: list[dict[str, Any]]) -> dict[str, Any]:
    scored = score_conflicts(report.conflicts, bugs)
    scored.update(
        {
            "mode": report.mode,
            "steps": report.steps,
            "prompt_chars": report.prompt_chars,
            "estimated_tokens": report.estimated_tokens,
            "hallucination_rate": round(report.verification.hallucination_rate, 4),
            "reported": len(report.reported_before_verification),
            "kept": len(report.conflicts),
            "rejected_citations": report.verification.rejected,
            "stopped_reason": report.stopped_reason,
        }
    )
    return scored


def markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| mode | precision | recall | f1 | hallucination_rate | steps | prompt_chars | est_tokens | kept/reported |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for row in rows:
        lines.append(
            "| {mode} | {precision:.2f} | {recall:.2f} | {f1:.2f} | {hallucination_rate:.2f} | {steps} | {prompt_chars} | {estimated_tokens} | {kept}/{reported} |".format(
                **row
            )
        )
    return "\n".join(lines)
