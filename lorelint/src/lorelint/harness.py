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
Use the tools to inspect files. Do not invent citations.
When finished, reply with JSON only:
{"conflicts":[{"id":"C1","category":"numeric_mismatch","severity":"medium","summary":"...","suggestion":"...","evidence":[{"path":"relative/path","start_line":1,"end_line":1,"quote":"verbatim snippet"}]}]}
Each conflict needs evidence with a real path, 1-indexed inclusive lines, and a verbatim quote from those lines.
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


def parse_conflicts(content: str | None) -> list[Conflict]:
    if not content:
        return []
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    raw = data.get("conflicts") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        return []
    conflicts: list[Conflict] = []
    for index, item in enumerate(raw, start=1):
        if isinstance(item, dict):
            conflicts.append(Conflict.from_dict(item, fallback_id=f"C{index}"))
    return conflicts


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

    def run(self) -> RunReport:
        config = self.config
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Audit this game repository for consistency bugs. "
                    "Start by listing files, then search and read the places that disagree."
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

        for step in range(1, config.max_steps + 1):
            messages, compacted = compact_messages(
                messages,
                config.max_context_chars,
                config.keep_recent_tool_results,
            )
            report.compactions += compacted
            current = message_chars(messages)
            report.peak_context_chars = max(report.peak_context_chars, current)
            report.prompt_chars += current
            response = self.client.complete(messages, tools=TOOL_SCHEMAS)
            report.steps = step

            if not response.tool_calls:
                report.reported_before_verification = parse_conflicts(response.content)
                stopped = "final_answer"
                break

            messages.append(_assistant_tool_message(response))
            aborted = False
            for call in response.tool_calls:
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
        report.reported_before_verification = parse_conflicts(response.content)
        report.conflicts = list(report.reported_before_verification)
        report.stopped_reason = "final_answer"
        scored = self.verifier.verify(report.reported_before_verification)
        report.verification = scored.summary
        return report
