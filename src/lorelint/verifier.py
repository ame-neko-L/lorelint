"""Hard evidence checks against files on disk.

The verifier does not judge whether a conflict is semantically real. It
only checks that every citation exists: the file is inside the repo, the
line range is in bounds, and the quoted snippet actually occurs in those
lines after whitespace normalization. A conflict survives only when it
has at least one citation and every citation passes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from lorelint.models import (
    Conflict,
    Evidence,
    RejectedConflict,
    VerificationSummary,
)
from lorelint.tools import RepoToolchain, ToolError


_WHITESPACE = re.compile(r"\s+")


def normalize_snippet(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


@dataclass
class EvidenceCheck:
    evidence: Evidence
    ok: bool
    reason: str = ""


@dataclass
class VerificationResult:
    verified: list[Conflict] = field(default_factory=list)
    rejected: list[RejectedConflict] = field(default_factory=list)
    summary: VerificationSummary = field(default_factory=VerificationSummary)


class EvidenceVerifier:
    def __init__(self, toolchain: RepoToolchain) -> None:
        self.toolchain = toolchain

    def verify_evidence(self, evidence: Evidence) -> EvidenceCheck:
        if not evidence.path:
            return EvidenceCheck(evidence, False, "missing path")
        try:
            target = self.toolchain.resolve_inside(evidence.path)
        except ToolError as exc:
            return EvidenceCheck(evidence, False, str(exc))
        if not target.exists() or not target.is_file():
            return EvidenceCheck(evidence, False, f"file not found: {evidence.path}")
        try:
            lines = target.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            return EvidenceCheck(evidence, False, f"file is not utf-8 text: {evidence.path}")

        start = evidence.start_line
        end = evidence.end_line
        if start < 1 or end < start:
            return EvidenceCheck(evidence, False, f"invalid line range {start}-{end}")
        if end > len(lines):
            return EvidenceCheck(
                evidence,
                False,
                f"line range {start}-{end} exceeds file length {len(lines)}",
            )
        quote = normalize_snippet(evidence.quote)
        if not quote:
            return EvidenceCheck(evidence, False, "empty quote")
        window = normalize_snippet("\n".join(lines[start - 1 : end]))
        if quote not in window:
            return EvidenceCheck(
                evidence,
                False,
                f"quote not found in {evidence.path}:{start}-{end}",
            )
        return EvidenceCheck(evidence, True, "")

    def verify(self, conflicts: list[Conflict]) -> VerificationResult:
        verified: list[Conflict] = []
        rejected: list[RejectedConflict] = []
        for conflict in conflicts:
            reasons: list[str] = []
            if not conflict.evidence:
                reasons.append("no evidence cited")
            for evidence in conflict.evidence:
                check = self.verify_evidence(evidence)
                if not check.ok:
                    reasons.append(check.reason)
            if reasons:
                rejected.append(RejectedConflict(conflict, reasons))
            else:
                verified.append(conflict)
        summary = VerificationSummary(
            checked=len(conflicts),
            verified=len(verified),
            rejected=len(rejected),
        )
        return VerificationResult(verified, rejected, summary)
