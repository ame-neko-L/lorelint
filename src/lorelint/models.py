"""Data structures shared by the tools, harness, verifier, and eval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


CATEGORIES = (
    "numeric_mismatch",
    "dangling_reference",
    "timeline_contradiction",
    "rule_conflict",
)

SEVERITIES = ("low", "medium", "high")


@dataclass
class Evidence:
    """A citation the agent claims supports a conflict.

    Lines are 1-indexed and inclusive. `quote` must be a verbatim snippet
    from that line range; the verifier checks this against disk.
    """

    path: str
    start_line: int
    end_line: int
    quote: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Evidence":
        start = int(data.get("start_line", data.get("line", 0)) or 0)
        end = int(data.get("end_line", start) or start)
        return cls(
            path=str(data.get("path", "")).strip(),
            start_line=start,
            end_line=end,
            quote=str(data.get("quote", "")),
        )


@dataclass
class Conflict:
    """One reported inconsistency between two or more places in the repo."""

    id: str
    category: str
    severity: str
    summary: str
    evidence: list[Evidence] = field(default_factory=list)
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "severity": self.severity,
            "summary": self.summary,
            "suggestion": self.suggestion,
            "evidence": [item.to_dict() for item in self.evidence],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], fallback_id: str) -> "Conflict":
        raw_evidence = data.get("evidence") or []
        evidence = [
            Evidence.from_dict(item) for item in raw_evidence if isinstance(item, dict)
        ]
        category = str(data.get("category", "")).strip() or "rule_conflict"
        severity = str(data.get("severity", "medium")).strip() or "medium"
        return cls(
            id=str(data.get("id") or fallback_id),
            category=category,
            severity=severity,
            summary=str(data.get("summary", "")).strip(),
            evidence=evidence,
            suggestion=str(data.get("suggestion", "")).strip(),
        )

    def cited_paths(self) -> list[str]:
        return [item.path for item in self.evidence]


@dataclass
class ToolCallRecord:
    """One tool invocation inside the agent loop, kept for trace replay."""

    step: int
    name: str
    arguments: dict[str, Any]
    output: str
    truncated: bool = False
    duplicate: bool = False
    error: str | None = None
    output_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HarnessConfig:
    """Budgets and feature flags for one audit run.

    max_context_chars is a character budget, used as a cheap stand-in for
    tokens (about 4 chars per token for mixed Chinese/English text is not
    assumed; we report both chars and chars/4).
    """

    max_steps: int = 28
    max_context_chars: int = 24_000
    max_duplicate_calls: int = 2
    tool_output_limit: int = 3_500
    verifier_enabled: bool = True
    keep_recent_tool_results: int = 4
    baseline_repo_char_budget: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RejectedConflict:
    conflict: Conflict
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        payload = self.conflict.to_dict()
        payload["rejection_reasons"] = list(self.reasons)
        return payload


@dataclass
class VerificationSummary:
    checked: int = 0
    verified: int = 0
    rejected: int = 0

    @property
    def hallucination_rate(self) -> float:
        if self.checked == 0:
            return 0.0
        return self.rejected / self.checked

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "verified": self.verified,
            "rejected": self.rejected,
            "hallucination_rate": round(self.hallucination_rate, 4),
        }


@dataclass
class RunReport:
    """Full result of one baseline or harness run."""

    mode: str
    repo: str
    conflicts: list[Conflict] = field(default_factory=list)
    rejected: list[RejectedConflict] = field(default_factory=list)
    reported_before_verification: list[Conflict] = field(default_factory=list)
    trace: list[ToolCallRecord] = field(default_factory=list)
    steps: int = 0
    prompt_chars: int = 0
    peak_context_chars: int = 0
    compactions: int = 0
    duplicate_nudges: int = 0
    stopped_reason: str = ""
    verifier_enabled: bool = False
    verification: VerificationSummary = field(default_factory=VerificationSummary)
    notes: list[str] = field(default_factory=list)
    final_response: str = ""

    @property
    def estimated_tokens(self) -> int:
        return (self.prompt_chars + 3) // 4

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "repo": self.repo,
            "stopped_reason": self.stopped_reason,
            "verifier_enabled": self.verifier_enabled,
            "steps": self.steps,
            "prompt_chars": self.prompt_chars,
            "estimated_tokens": self.estimated_tokens,
            "peak_context_chars": self.peak_context_chars,
            "compactions": self.compactions,
            "duplicate_nudges": self.duplicate_nudges,
            "verification": self.verification.to_dict(),
            "conflicts": [item.to_dict() for item in self.conflicts],
            "rejected": [item.to_dict() for item in self.rejected],
            "reported_before_verification": [
                item.to_dict() for item in self.reported_before_verification
            ],
            "trace": [item.to_dict() for item in self.trace],
            "notes": list(self.notes),
            "final_response": self.final_response,
        }
