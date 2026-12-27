"""LLM clients: a protocol, an OpenAI-compatible HTTP client, and an offline mock."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from lorelint.tools import RepoToolchain


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        ...


class OpenAICompatibleClient:
    """Chat Completions client using only urllib.

    Works with any server that accepts the OpenAI chat format, including
    OpenAI, Grok, and DeepSeek. Configure with constructor args or env:
    LORELINT_BASE_URL, LORELINT_API_KEY, LORELINT_MODEL.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LORELINT_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("LORELINT_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.model = model or os.environ.get("LORELINT_MODEL") or "gpt-4o-mini"
        self.timeout = timeout

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(
                "missing API key: set LORELINT_API_KEY or OPENAI_API_KEY, or pass --mock"
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP {exc.code}: {detail[:500]}") from exc
        message = body["choices"][0]["message"]
        calls: list[ToolCall] = []
        for raw in message.get("tool_calls") or []:
            function = raw.get("function") or {}
            arguments = function.get("arguments") or "{}"
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError:
                    parsed = {}
            else:
                parsed = dict(arguments)
            calls.append(
                ToolCall(
                    id=str(raw.get("id") or f"call_{len(calls)}"),
                    name=str(function.get("name") or ""),
                    arguments=parsed,
                )
            )
        return LLMResponse(content=message.get("content"), tool_calls=calls)


# Each planted finding is located by a stable snippet, so line numbers stay
# correct if surrounding prose is edited. The mock still cites the real line.
_FINDINGS: list[dict[str, Any]] = [
    {
        "id": "BUG-01",
        "category": "numeric_mismatch",
        "severity": "medium",
        "summary": "引火斩的冷却在守灯人闲谈里是 2 回合，技能表 wick_slash 写的是 4。",
        "suggestion": "统一引火斩冷却，并注明以技能表为准。",
        "cites": [
            ("dialogue/npc_lantern_keeper.md", "冷却 2 回合"),
            ("data/skills/wick_slash.json", '"cooldown": 4'),
        ],
    },
    {
        "id": "BUG-02",
        "category": "numeric_mismatch",
        "severity": "medium",
        "summary": "余烬爆的能量消耗在世界观入门册里是 30，ember_burst 写的是 45。",
        "suggestion": "把入门册的能量消耗改成与技能表一致。",
        "cites": [
            ("lore/world_overview.md", "余烬爆消耗 30 点灯芯能量"),
            ("data/skills/ember_burst.json", '"energy_cost": 45'),
        ],
    },
    {
        "id": "BUG-03",
        "category": "numeric_mismatch",
        "severity": "medium",
        "summary": "纸障护盾在纸市对话里是 20，paper_ward 的 shield 是 12。",
        "suggestion": "统一纸障护盾数值。",
        "cites": [
            ("dialogue/chapter_02_market.md", "挡住 20 点伤害"),
            ("data/skills/paper_ward.json", '"shield": 12'),
        ],
    },
    {
        "id": "BUG-04",
        "category": "numeric_mismatch",
        "severity": "low",
        "summary": "灰雨伤害在丢失的灯芯任务日志里是 18，ash_rain 的 damage 是 26。",
        "suggestion": "更新任务日志中的灰雨伤害。",
        "cites": [
            ("quests/q_lost_wick.md", "灰雨的伤害是 18"),
            ("data/skills/ash_rain.json", '"damage": 26'),
        ],
    },
    {
        "id": "BUG-05",
        "category": "dangling_reference",
        "severity": "high",
        "summary": "纸市欠账任务奖励引用了不存在的 item_id moon_paper_seal。",
        "suggestion": "补上该物品，或改成物品表里已有的奖励。",
        "cites": [("quests/q_market_debt.md", "moon_paper_seal")],
    },
    {
        "id": "BUG-06",
        "category": "dangling_reference",
        "severity": "high",
        "summary": "墨蛾眷属掉落引用了不存在的 item_id ink_pearl_fragment。",
        "suggestion": "删除该掉落或在物品表中补上 ink_pearl_fragment。",
        "cites": [("data/enemies/drop_tables.json", "ink_pearl_fragment")],
    },
    {
        "id": "BUG-07",
        "category": "dangling_reference",
        "severity": "high",
        "summary": "墨蛾君的技能列表引用了不存在的 skill_id shadow_fold。",
        "suggestion": "补上 shadow_fold 技能文件，或改成已有技能。",
        "cites": [("data/enemies/boss_ink_moth.json", '"shadow_fold"')],
    },
    {
        "id": "BUG-08",
        "category": "dangling_reference",
        "severity": "high",
        "summary": "窑底誓约奖励引用了不存在的 skill_id lantern_nova。",
        "suggestion": "补上 lantern_nova，或改成已有技能。",
        "cites": [("quests/q_kiln_oath.md", "skill_id: lantern_nova")],
    },
    {
        "id": "BUG-09",
        "category": "timeline_contradiction",
        "severity": "high",
        "summary": "沈砚在灯历 312 年已死且没有复活，第三章井边却让他以活人身份说话。",
        "suggestion": "删掉第三章的活人对话，或补写明确的复活。",
        "cites": [
            ("lore/timeline.md", "沈砚没有被折回"),
            ("dialogue/chapter_03_well.md", "沈砚：你也下来了"),
        ],
    },
    {
        "id": "BUG-10",
        "category": "timeline_contradiction",
        "severity": "high",
        "summary": "人物志说青穗在本次下行前死于窑火，第二章纸市却由青穗本人摆摊。",
        "suggestion": "改成学徒代管，或修正人物志的死亡记录。",
        "cites": [
            ("lore/characters.md", "青穗在窑火里死去"),
            ("dialogue/chapter_02_market.md", "青穗：是我"),
        ],
    },
    {
        "id": "BUG-11",
        "category": "timeline_contradiction",
        "severity": "medium",
        "summary": "年表说墨蛾君已被烧死且没有继任者，首领对话却让墨蛾君本人活着出场。",
        "suggestion": "统一墨蛾君是否在第一次封灯中死亡。",
        "cites": [
            ("lore/timeline.md", "墨蛾君在第一次封灯中被烧死"),
            ("dialogue/boss_ink_moth.md", "我就是墨蛾君本人"),
        ],
    },
    {
        "id": "BUG-12",
        "category": "rule_conflict",
        "severity": "high",
        "summary": "战斗规则说回合结束灯芯能量清零，成长文档说剩余能量保留到下一回合。",
        "suggestion": "裁定能量是否跨回合保留，并改掉另一份文档。",
        "cites": [
            ("design_docs/combat_rules.md", "灯芯能量清零"),
            ("design_docs/progression.md", "剩余的灯芯能量会保留到下一回合"),
        ],
    },
    {
        "id": "BUG-13",
        "category": "rule_conflict",
        "severity": "medium",
        "summary": "战斗规则说眩晕取消已排队行动，状态文档说眩晕不打断已提交的行动。",
        "suggestion": "统一眩晕是否取消本回合已提交的行动。",
        "cites": [
            ("design_docs/combat_rules.md", "眩晕拥有最高优先级"),
            ("design_docs/status_effects.md", "眩晕不会打断本回合已经提交的行动"),
        ],
    },
    {
        "id": "BUG-14",
        "category": "rule_conflict",
        "severity": "medium",
        "summary": "经济文档规定消耗品堆叠上限是 5，灯油的 stack_max 是 9。",
        "suggestion": "把灯油堆叠改成 5，或修改经济文档上限。",
        "cites": [
            ("design_docs/economy.md", "堆叠上限是 5"),
            ("data/items/consumables.csv", "lamp_oil,灯油,9,8"),
        ],
    },
    {
        "id": "BUG-15",
        "category": "numeric_mismatch",
        "severity": "low",
        "summary": "势力抄本说纸傀生命值是 40，enemies.json 里 paper_puppet 的 hp 是 65。",
        "suggestion": "统一纸傀生命值。",
        "cites": [
            ("lore/factions.md", "纸傀的生命值在民间抄本里记作 40"),
            ("data/enemies/enemies.json", '"hp": 65'),
        ],
    },
    {
        "id": "BUG-16",
        "category": "rule_conflict",
        "severity": "medium",
        "summary": "折步说明写可以无视眩晕并移动，状态文档规定眩晕期间禁止折步移动。",
        "suggestion": "统一折步能否无视眩晕。",
        "cites": [
            ("data/skills/fold_step.json", "折步可以无视眩晕并移动到相邻格"),
            ("design_docs/status_effects.md", "禁止一切移动，包括折步"),
        ],
    },
]


def _locate(root: Path, rel: str, needle: str) -> tuple[int, str]:
    lines = (root / rel).read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines, start=1):
        if needle in line:
            return index, line.strip()
    raise RuntimeError(f"mock fixture snippet not found: {rel}: {needle}")


def _finding_payload(root: Path, finding: dict[str, Any]) -> dict[str, Any]:
    evidence = []
    for rel, needle in finding["cites"]:
        line, quote = _locate(root, rel, needle)
        evidence.append(
            {
                "path": rel,
                "start_line": line,
                "end_line": line,
                "quote": quote,
            }
        )
    return {
        "id": finding["id"],
        "category": finding["category"],
        "severity": finding["severity"],
        "summary": finding["summary"],
        "suggestion": finding["suggestion"],
        "evidence": evidence,
    }


def _hallucinations() -> list[dict[str, Any]]:
    return [
        {
            "id": "HALLUC-01",
            "category": "numeric_mismatch",
            "severity": "low",
            "summary": "引火斩的冷却被说成 9 回合，但技能表里没有这个数字。",
            "suggestion": "无需修改。",
            "evidence": [
                {
                    "path": "data/skills/wick_slash.json",
                    "start_line": 4,
                    "end_line": 4,
                    "quote": '"cooldown": 9',
                }
            ],
        },
        {
            "id": "HALLUC-02",
            "category": "dangling_reference",
            "severity": "low",
            "summary": "声称存在一份并不存在的月纸印物品文件。",
            "suggestion": "无需修改。",
            "evidence": [
                {
                    "path": "data/items/moon_paper_seal.json",
                    "start_line": 1,
                    "end_line": 1,
                    "quote": "moon_paper_seal",
                }
            ],
        },
        {
            "id": "HALLUC-03",
            "category": "rule_conflict",
            "severity": "low",
            "summary": "引用了纸障护盾原文，但行号指到了文件开头的错误位置。",
            "suggestion": "无需修改。",
            "evidence": [
                {
                    "path": "data/skills/paper_ward.json",
                    "start_line": 1,
                    "end_line": 1,
                    "quote": '"shield": 12',
                }
            ],
        },
    ]


_SCRIPT: list[tuple[str, dict[str, Any]]] = [
    ("list_files", {}),
    ("list_files", {"subdir": "data/skills"}),
    ("search_text", {"pattern": "冷却|cooldown", "glob": "*"}),
    ("read_lines", {"path": "data/skills/wick_slash.json", "start_line": 1, "end_line": 12}),
    ("parse_data_file", {"path": "data/skills/ember_burst.json"}),
    ("search_text", {"pattern": "moon_paper_seal|ink_pearl_fragment|shadow_fold|lantern_nova", "glob": "*"}),
    ("parse_data_file", {"path": "data/items/items.json"}),
    ("read_lines", {"path": "lore/timeline.md", "start_line": 1, "end_line": 12}),
    ("search_text", {"pattern": "沈砚|青穗|墨蛾君", "glob": "*.md"}),
    ("read_lines", {"path": "design_docs/combat_rules.md", "start_line": 1, "end_line": 20}),
    ("read_lines", {"path": "design_docs/status_effects.md", "start_line": 1, "end_line": 16}),
    ("parse_data_file", {"path": "data/items/consumables.csv"}),
    ("search_text", {"pattern": "折步|堆叠|纸傀", "glob": "*"}),
]


class MockRuleDrivenClient:
    """Deterministic offline client that imitates multi-step tool use.

    Harness runs walk a fixed investigation script, then return the planted
    findings plus three citations that do not match the files. Baseline runs
    only report a finding when every cited quote is still present in the
    stuffed prompt, which is how truncation shows up as missed bugs.

    This mock checks the pipeline. It is not a measurement of a real model.
    """

    def __init__(self, repo_root: str | Path) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.toolchain = RepoToolchain(self.repo_root)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if tools:
            return self._harness_turn(messages)
        return self._baseline_turn(messages)

    def _harness_turn(self, messages: list[dict[str, Any]]) -> LLMResponse:
        tool_results = [m for m in messages if m.get("role") == "tool"]
        if any("duplicate tool call" in str(m.get("content") or "") for m in tool_results[-1:]):
            return LLMResponse(content=self._final_json(include_hallucinations=True))
        index = len(tool_results)
        if index < len(_SCRIPT):
            name, arguments = _SCRIPT[index]
            return LLMResponse(
                tool_calls=[ToolCall(id=f"mock_{index}", name=name, arguments=dict(arguments))]
            )
        return LLMResponse(content=self._final_json(include_hallucinations=True))

    def _baseline_turn(self, messages: list[dict[str, Any]]) -> LLMResponse:
        prompt = "\n".join(str(m.get("content") or "") for m in messages)
        reported = []
        for finding in _FINDINGS:
            payload = _finding_payload(self.repo_root, finding)
            if all(item["quote"] in prompt for item in payload["evidence"]):
                reported.append(payload)
        reported.extend(_hallucinations())
        return LLMResponse(content=json.dumps({"conflicts": reported}, ensure_ascii=False))

    def _final_json(self, include_hallucinations: bool) -> str:
        reported = [_finding_payload(self.repo_root, finding) for finding in _FINDINGS]
        if include_hallucinations:
            reported.extend(_hallucinations())
        return json.dumps({"conflicts": reported}, ensure_ascii=False)
