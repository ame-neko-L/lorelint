"""Agent loop, context budget, duplicate-call breaker, and full-context baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lorelint.llm import LLMClient, LLMResponse
from lorelint.models import Conflict, HarnessConfig, RunReport, ToolCallRecord
from lorelint.tools import TOOL_SCHEMAS, RepoToolchain
from lorelint.verifier import EvidenceVerifier


SYSTEM_PROMPT = """You are LoreLint, an auditor for game repositories.
Find consistency bugs across lore, dialogue, quests, design docs, and data tables.
Categories: numeric_mismatch, dangling_reference, timeline_contradiction, rule_conflict.

Work systematically:
1. Inventory the repository first with list_files, then identify the main content areas.
2. Check all four categories. Compare numbers that appear in prose with their canonical data tables, verify that referenced ids are defined, compare timeline/character facts with later scenes, and compare rules in different design documents.
3. Use broad searches and targeted read_lines calls. Tool output can be truncated; read the relevant line ranges instead of assuming what was cut off. If a search misses a spelling or case, try a case-insensitive pattern or a synonym.
4. A conflict needs two or more cited passages that actually disagree, or a cited id/path that cannot be resolved. Do not report a fact as a conflict merely because one source mentions it and another omits it. Do not stop at the first finding: cover the major content areas and cross-references before finishing.
5. Do not invent citations. Every evidence item needs a real relative path, a 1-indexed inclusive line range, and a verbatim quote from those lines.

When finished, reply with JSON only:
{"conflicts":[{"id":"C1","category":"numeric_mismatch","severity":"medium","summary":"...","suggestion":"...","evidence":[{"path":"relative/path","start_line":1,"end_line":1,"quote":"verbatim snippet"}]}]}
"""

FINALIZE_PROMPT = """The tool phase is over. Tools are disabled for this turn.
Review the evidence already in the conversation and return the final audit report now as JSON only.
Include every conflict you can support with the evidence you already have. Do not invent citations.
If no conflict is supportable, return {"conflicts":[]}.
"""

REPAIR_PROMPT = """Your previous reply did not contain a parseable conflict report.
Reply now with one JSON object only, using this schema:
{"conflicts":[{"id":"C1","category":"numeric_mismatch","severity":"medium","summary":"...","suggestion":"...","evidence":[{"path":"relative/path","start_line":1,"end_line":1,"quote":"verbatim snippet"}]}]}
If no conflict is supportable, return {"conflicts":[]}.
"""

BASELINE_PROMPT = """You are LoreLint, an auditor for game repositories.
The entire repository is included below, possibly truncated to fit the context budget.
Find consistency bugs and reply with JSON only, using the same conflict schema:
{"conflicts":[{"id":"C1","category":"numeric_mismatch","severity":"medium","summary":"...","suggestion":"...","evidence":[{"path":"relative/path","start_line":1,"end_line":1,"quote":"verbatim snippet"}]}]}
Categories: numeric_mismatch, dangling_reference, timeline_contradiction, rule_conflict.
"""


def message_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        total += len(str(message.get("content") or ""))
        if message.get("tool_calls"):
            total += len(json.dumps(message["tool_calls"], ensure_ascii=False))
    return total


def _iter_json_values(text: str) -> list[Any]:
    """Yield top-level JSON values embedded in prose or code fences."""

    decoder = json.JSONDecoder()
    values: list[Any] = []
    index = 0
    while index < len(text):
        starts = [pos for pos in (text.find("{", index), text.find("[", index)) if pos >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        values.append(value)
        index = end
    return values


def _conflicts_from_payload(payload: Any) -> list[Conflict] | None:
    """Coerce a decoded JSON value into conflicts, or return None if it is not a report."""

    raw: Any = None
    if isinstance(payload, dict):
        raw = payload.get("conflicts")
        if raw is None:
            raw = payload.get("findings")
        if isinstance(raw, list):
            pass
        elif "category" in payload and ("evidence" in payload or "summary" in payload):
            raw = [payload]
        else:
            return None
    elif isinstance(payload, list):
        if not payload:
            return []
        if not all(isinstance(item, dict) for item in payload):
            return None
        if not any(
            "category" in item or "evidence" in item or "summary" in item
            for item in payload
        ):
            return None
        raw = payload
    else:
        return None

    conflicts: list[Conflict] = []
    for index, item in enumerate(raw, start=1):
        if isinstance(item, dict):
            conflicts.append(Conflict.from_dict(item, fallback_id=f"C{index}"))
    return conflicts


def parse_conflicts_with_status(content: str | None) -> tuple[list[Conflict], bool]:
    """Parse a conflict report and report whether a report-shaped JSON value was found."""

    if not content or not content.strip():
        return [], False
    text = content.lstrip("\ufeff")
    for payload in _iter_json_values(text):
        conflicts = _conflicts_from_payload(payload)
        if conflicts is not None:
            return conflicts, True
    return [], False


def parse_conflicts(content: str | None) -> list[Conflict]:
    return parse_conflicts_with_status(content)[0]


def compact_messages(
    messages: list[dict[str, Any]],
    budget: int,
    keep_recent_tool_results: int,
) -> tuple[list[dict[str, Any]], int]:
    """Shrink history until it fits the character budget.

    Older tool results are replaced with a stub first, newest results kept.
    If that is not enough, the oldest tool-call turns are dropped, while the
    system prompt and the original user task stay.
    """
    compactions = 0
    if message_chars(messages) <= budget:
        return messages, compactions

    tool_indexes = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    protected = set(tool_indexes[-keep_recent_tool_results:]) if keep_recent_tool_results else set()
    for index in tool_indexes:
        if message_chars(messages) <= budget:
            break
        if index in protected:
            continue
        content = str(messages[index].get("content") or "")
        if content.startswith("[compacted"):
            continue
        messages[index] = dict(messages[index])
        messages[index]["content"] = "[compacted tool output]"
        compactions += 1

    while message_chars(messages) > budget and len(messages) > 3:
        drop_at = None
        for index, message in enumerate(messages):
            if index < 2:
                continue
            if message.get("role") in {"assistant", "tool", "user"}:
                drop_at = index
                break
        if drop_at is None:
            break
        del messages[drop_at]
        compactions += 1

    if message_chars(messages) > budget and messages:
        # Last resort: trim the largest remaining content, but keep a marker.
        largest = max(range(len(messages)), key=lambda i: len(str(messages[i].get("content") or "")))
        content = str(messages[largest].get("content") or "")
        overflow = message_chars(messages) - budget
        keep = max(0, len(content) - overflow - 32)
        messages[largest] = dict(messages[largest])
        messages[largest]["content"] = content[:keep] + "\n...[context truncated]"
        compactions += 1
    return messages, compactions


def _call_key(name: str, arguments: dict[str, Any]) -> str:
    return name + ":" + json.dumps(arguments, ensure_ascii=False, sort_keys=True)


def _assistant_tool_message(response: LLMResponse) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": response.content or "",
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False),
                },
            }
            for call in response.tool_calls
        ],
    }


class AgentHarness:
    """Tool-using audit loop with budget, circuit breaker, and optional verifier."""

    def __init__(
        self,
        repo: str | Path,
        client: LLMClient,
        config: HarnessConfig | None = None,
    ) -> None:
        self.repo = Path(repo).resolve()
        self.client = client
        self.config = config or HarnessConfig()
        self.tools = RepoToolchain(self.repo, output_limit=self.config.tool_output_limit)
        self.verifier = EvidenceVerifier(self.tools)

    def _complete(
        self,
        messages: list[dict[str, Any]],
        report: RunReport,
        tools: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], LLMResponse]:
        messages, compacted = compact_messages(
            messages,
            self.config.max_context_chars,
            self.config.keep_recent_tool_results,
        )
        report.compactions += compacted
        current = message_chars(messages)
        report.peak_context_chars = max(report.peak_context_chars, current)
        report.prompt_chars += current
        response = self.client.complete(messages, tools=tools)
        return messages, response

    def _force_final_answer(
        self,
        messages: list[dict[str, Any]],
        report: RunReport,
        reason: str,
        previous_content: str | None = None,
    ) -> bool:
        """Ask for a no-tools JSON summary after max steps, a breaker abort, or a bad final reply."""

        if previous_content is not None:
            if previous_content:
                messages.append({"role": "assistant", "content": previous_content})
            prompts = [REPAIR_PROMPT, REPAIR_PROMPT]
        else:
            prompts = [FINALIZE_PROMPT, REPAIR_PROMPT]

        for prompt in prompts:
            messages.append({"role": "user", "content": prompt})
            report.steps += 1
            messages, response = self._complete(messages, report, None)
            content = response.content or ""
            report.final_response = content
            conflicts, parsed = parse_conflicts_with_status(content)
            if parsed:
                report.reported_before_verification = conflicts
                report.notes.append(
                    f"forced final summary after {reason}: parsed {len(conflicts)} conflict(s)"
                )
                return True
            if content:
                messages.append({"role": "assistant", "content": content})

        report.reported_before_verification = []
        report.notes.append(
            f"forced final summary after {reason}: final JSON was not parseable"
        )
        return False

    def run(self) -> RunReport:
        config = self.config
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Audit this game repository for consistency bugs. "
                    "Start by listing files, then search and read the places that disagree. "
                    "Work through all four categories and do not stop after the first finding."
                ),
            },
        ]
        report = RunReport(
            mode="harness_with_verifier" if config.verifier_enabled else "harness_no_verifier",
            repo=str(self.repo),
            verifier_enabled=config.verifier_enabled,
        )
        seen: dict[str, int] = {}
        consecutive_duplicate_blocks = 0
        stopped = "max_steps"
        final_parsed = True
        final_content: str | None = None

        for step in range(1, config.max_steps + 1):
            messages, response = self._complete(messages, report, TOOL_SCHEMAS)
            report.steps = step

            if not response.tool_calls:
                final_content = response.content or ""
                report.final_response = final_content
                report.reported_before_verification, final_parsed = parse_conflicts_with_status(
                    response.content
                )
                stopped = "final_answer"
                break

            messages.append(_assistant_tool_message(response))
            aborted = False
            for call_index, call in enumerate(response.tool_calls):
                key = _call_key(call.name, call.arguments)
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > config.max_duplicate_calls:
                    consecutive_duplicate_blocks += 1
                    report.duplicate_nudges += 1
                    nudge = (
                        "duplicate tool call blocked: "
                        f"{call.name} was already called with the same arguments "
                        f"{seen[key] - 1} times. Use a different query or finish."
                    )
                    report.trace.append(
                        ToolCallRecord(
                            step=step,
                            name=call.name,
                            arguments=call.arguments,
                            output=nudge,
                            duplicate=True,
                            output_chars=len(nudge),
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": nudge,
                        }
                    )
                    if consecutive_duplicate_blocks >= 2:
                        stopped = "duplicate_abort"
                        aborted = True
                        for skipped in response.tool_calls[call_index + 1 :]:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": skipped.id,
                                    "content": "skipped: duplicate-call breaker aborted the run",
                                }
                            )
                        break
                    continue

                consecutive_duplicate_blocks = 0
                outcome = self.tools.dispatch(call.name, call.arguments)
                report.trace.append(
                    ToolCallRecord(
                        step=step,
                        name=call.name,
                        arguments=call.arguments,
                        output=outcome.output,
                        truncated=outcome.truncated,
                        error=outcome.error,
                        output_chars=len(outcome.output),
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": outcome.output,
                    }
                )
            if aborted:
                break
        else:
            stopped = "max_steps"

        report.stopped_reason = stopped
        if stopped != "final_answer":
            self._force_final_answer(messages, report, stopped)
        elif not final_parsed:
            self._force_final_answer(
                messages,
                report,
                "unparseable final answer",
                previous_content=final_content,
            )
        self._apply_verifier(report)
        return report

    def _apply_verifier(self, report: RunReport) -> None:
        result = self.verifier.verify(report.reported_before_verification)
        report.verification = result.summary
        if self.config.verifier_enabled:
            report.conflicts = result.verified
            report.rejected = result.rejected
        else:
            report.conflicts = list(report.reported_before_verification)
            report.rejected = []
            report.notes.append(
                "verifier disabled: output keeps unverified citations; "
                "verification summary still scores them"
            )


class FullContextBaseline:
    """Stuff the repository into one prompt, truncating at the character budget."""

    def __init__(
        self,
        repo: str | Path,
        client: LLMClient,
        config: HarnessConfig | None = None,
    ) -> None:
        self.repo = Path(repo).resolve()
        self.client = client
        self.config = config or HarnessConfig()
        self.tools = RepoToolchain(self.repo, output_limit=self.config.tool_output_limit)
        self.verifier = EvidenceVerifier(self.tools)

    def build_prompt(self) -> tuple[str, bool]:
        budget = self.config.baseline_repo_char_budget
        if budget is None:
            budget = self.config.max_context_chars
        chunks: list[str] = []
        used = 0
        truncated = False
        files = sorted(
            path
            for path in self.repo.rglob("*")
            if path.is_file() and not any(part.startswith(".") for part in path.relative_to(self.repo).parts)
        )
        for path in files:
            rel = path.relative_to(self.repo).as_posix()
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            block = f"===== FILE: {rel} =====\n{text}\n"
            if used + len(block) > budget:
                remain = budget - used
                if remain > 0:
                    chunks.append(block[:remain] + "\n...[repo truncated]")
                truncated = True
                break
            chunks.append(block)
            used += len(block)
        return "".join(chunks), truncated

    def run(self) -> RunReport:
        dump, truncated = self.build_prompt()
        messages = [
            {"role": "system", "content": BASELINE_PROMPT},
            {"role": "user", "content": dump},
        ]
        report = RunReport(
            mode="full_context_baseline",
            repo=str(self.repo),
            verifier_enabled=False,
            steps=1,
        )
        report.prompt_chars = message_chars(messages)
        report.peak_context_chars = report.prompt_chars
        if truncated:
            report.notes.append("repository dump truncated to fit the context budget")
        response = self.client.complete(messages, tools=None)
        report.final_response = response.content or ""
        report.reported_before_verification = parse_conflicts(response.content)
        report.conflicts = list(report.reported_before_verification)
        report.stopped_reason = "final_answer"
        scored = self.verifier.verify(report.reported_before_verification)
        report.verification = scored.summary
        return report
