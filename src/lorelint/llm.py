"""LLM clients: a protocol, an OpenAI-compatible HTTP client, and an offline mock."""

from __future__ import annotations

import json
import os
import posixpath
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from lorelint.tools import TEXT_SUFFIXES, RepoToolchain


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


def _finding_payload(root: Path, finding: dict[str, Any]) -> dict[str, Any] | None:
    evidence = []
    for rel, needle in finding["cites"]:
        try:
            line, quote = _locate(root, rel, needle)
        except (FileNotFoundError, RuntimeError, UnicodeDecodeError):
            # The deterministic mock is also used as an offline showroom for
            # arbitrary uploads. Skip fixture findings that are not present.
            return None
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


# Lightweight, deterministic checks for arbitrary uploads. These are
# deliberately conservative: an item is reported only when the quoted text
# exists on disk and the same entity/field (or a literal relative path) is
# visible in two places.
_SCAN_REFERENCE_SUFFIXES = set(TEXT_SUFFIXES) | {
    ".markdown",
    ".jsonl",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
}

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "cooldown": ("cooldown", "cooldown_rounds", "cooldown_turns", "冷却", "冷却回合", "冷却时间"),
    "damage": ("damage", "damage_value", "伤害", "伤害值"),
    "energy_cost": ("energy_cost", "energy", "能量消耗", "消耗", "灯芯能量"),
    "shield": ("shield", "shield_value", "护盾", "护盾值", "护盾量"),
    "hp": ("hp", "health", "hit_points", "生命值", "生命", "血量"),
    "stack_max": ("stack_max", "stack_limit", "max_stack", "堆叠上限", "最大堆叠"),
    "range": ("range", "射程", "攻击距离"),
    "cost": ("cost", "price", "费用", "价格", "售价"),
    "duration": ("duration", "持续时间", "持续回合"),
    "power": ("power", "strength", "威力", "强度"),
    "armor": ("armor", "defense", "护甲", "防御力"),
}

_IGNORED_NUMERIC_FIELDS = {
    "id",
    "index",
    "order",
    "line",
    "lineno",
    "version",
    "schema_version",
    "format_version",
    "timestamp",
    "created_at",
    "updated_at",
}

_ENTITY_KEYS = (
    "id",
    "skill_id",
    "item_id",
    "enemy_id",
    "quest_id",
    "entity_id",
    "uid",
    "slug",
    "key",
    "code",
    "name",
    "title",
)

_GENERIC_CONTAINER_KEYS = {
    "skills",
    "items",
    "enemies",
    "quests",
    "data",
    "records",
    "entries",
    "stats",
    "attributes",
    "values",
    "fields",
    "list",
    "objects",
    "nodes",
    "table",
    "rows",
    "content",
    "meta",
    "metadata",
    "properties",
    "params",
    "config",
    "settings",
    "effects",
    "tags",
    "results",
    "payload",
    "body",
}

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])(?!\.\d)")
_BARE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])"
    r"((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:md|markdown|txt|json|jsonl|csv|yaml|yml|xml|png|jpe?g|gif|svg|webp))"
    r"(?![A-Za-z0-9_/-])(?!\.\w)",
    re.IGNORECASE,
)
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
_MARKDOWN_REF_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")


def _snake_case(value: str) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(value).strip())
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_").casefold()


_FIELD_ALIAS_LOOKUP: dict[str, str] = {}
for _canonical_field_name, _field_aliases in _FIELD_ALIASES.items():
    for _field_alias in (_canonical_field_name, *_field_aliases):
        _FIELD_ALIAS_LOOKUP[_snake_case(_field_alias)] = _canonical_field_name


def _alias_variants(value: str) -> set[str]:
    raw = str(value).strip()
    if not raw:
        return set()
    snake = _snake_case(raw)
    spaced = snake.replace("_", " ")
    variants = {
        raw,
        snake,
        spaced,
        spaced.replace(" ", "-"),
    }
    return {variant.strip().casefold() for variant in variants if variant.strip()}


def _alias_regex(aliases: set[str]) -> re.Pattern[str] | None:
    forms = sorted((alias for alias in aliases if alias), key=len, reverse=True)
    if not forms:
        return None
    pattern = "|".join(re.escape(alias) for alias in forms)
    return re.compile(
        r"(?<![A-Za-z0-9_])(?:" + pattern + r")(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


def _canonical_field(name: str) -> str:
    normalised = _snake_case(name)
    return _FIELD_ALIAS_LOOKUP.get(normalised, normalised)


def _field_alias_forms(field_name: str) -> set[str]:
    forms: set[str] = set()
    for alias in {field_name, *_FIELD_ALIASES.get(field_name, ())}:
        forms |= _alias_variants(alias)
    return forms


def _is_generic_container_key(value: str) -> bool:
    return _snake_case(value) in _GENERIC_CONTAINER_KEYS


def _is_ignored_numeric_field(field_name: str) -> bool:
    return (
        field_name in _IGNORED_NUMERIC_FIELDS
        or field_name.endswith("_id")
        or field_name.endswith("_version")
        or field_name.endswith("_index")
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _load_text_files(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    root_resolved = root.resolve()
    try:
        paths = sorted(root.rglob("*"))
    except OSError:
        return files
    for path in paths:
        try:
            if not path.is_file():
                continue
            resolved = path.resolve()
            resolved.relative_to(root_resolved)
            rel = path.relative_to(root).as_posix()
        except (OSError, RuntimeError, ValueError):
            continue
        if any(part.startswith(".") for part in Path(rel).parts):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            files[rel] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    return files


def _has_sample_fixtures(files: dict[str, str]) -> bool:
    return all(
        rel in files and needle in files[rel]
        for finding in _FINDINGS
        for rel, needle in finding["cites"]
    )


def _custom_read_plan(files: dict[str, str]) -> list[tuple[str, int]]:
    plan: list[tuple[str, int]] = []
    for rel, text in sorted(files.items()):
        lines = text.splitlines()
        if not lines:
            continue
        plan.append((rel, min(len(lines), 60)))
        if len(plan) >= 3:
            break
    return plan


def _parse_json_text(text: str) -> Any | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        stripped = text.lstrip("\ufeff \t\r\n")
        try:
            value, _ = json.JSONDecoder().raw_decode(stripped)
        except json.JSONDecodeError:
            return None
        return value


class _JSONLineIndex:
    """Find the real source line for a JSON field/value or string."""

    def __init__(self, text: str) -> None:
        self.lines = text.splitlines()
        self._field_candidates: dict[tuple[str, str], list[int]] = {}
        self._field_positions: dict[tuple[str, str], int] = {}

    def field_evidence(self, field_name: str, value: Any) -> tuple[int, int, str] | None:
        value_text = json.dumps(value, ensure_ascii=False)
        key = (field_name, value_text)
        if key not in self._field_candidates:
            pattern = re.compile(
                r'"' + re.escape(field_name) + r'"\s*:\s*' + re.escape(value_text) + r"(?![0-9.])"
            )
            self._field_candidates[key] = [
                index for index, line in enumerate(self.lines) if pattern.search(line)
            ]
        candidates = self._field_candidates[key]
        position = self._field_positions.get(key, 0)
        if candidates:
            line_index = candidates[min(position, len(candidates) - 1)]
            self._field_positions[key] = position + 1
            return line_index, line_index, self.lines[line_index].strip()
        return self._field_fallback(field_name, value_text)

    def _field_fallback(
        self, field_name: str, value_text: str
    ) -> tuple[int, int, str] | None:
        field_pattern = re.compile(r'"' + re.escape(field_name) + r'"\s*:')
        value_pattern = re.compile(
            r"(?<![0-9.])" + re.escape(value_text) + r"(?![0-9.])"
        )
        for index, line in enumerate(self.lines):
            if not field_pattern.search(line):
                continue
            if value_pattern.search(line):
                return index, index, line.strip()
            if index + 1 < len(self.lines) and value_pattern.search(self.lines[index + 1]):
                quote = line.strip() + " " + self.lines[index + 1].strip()
                return index, index + 1, quote
            return index, index, line.strip()
        return None

    def locate_value(self, value: str) -> tuple[int, str] | None:
        if not value:
            return None
        for index, line in enumerate(self.lines):
            if value in line:
                return index + 1, line.strip()
        encoded = json.dumps(value, ensure_ascii=False)
        for index, line in enumerate(self.lines):
            if encoded in line:
                return index + 1, line.strip()
        return None


@dataclass
class _NumericHit:
    path: str
    start_line: int
    end_line: int
    quote: str
    value: float
    display: str


@dataclass
class _EntityGroup:
    key: str
    label: str
    aliases: set[str] = field(default_factory=set)
    fields: dict[str, dict[float, list[_NumericHit]]] = field(default_factory=dict)

    def add(self, field_name: str, value: float, hit: _NumericHit) -> None:
        values = self.fields.setdefault(field_name, {})
        values.setdefault(float(value), []).append(hit)


class _EntityIndex:
    def __init__(self) -> None:
        self.groups: dict[str, _EntityGroup] = {}
        self.alias_to_key: dict[str, str] = {}

    def add(
        self,
        aliases: list[str],
        label: str,
        field_name: str,
        value: float,
        hit: _NumericHit,
    ) -> None:
        forms: set[str] = set()
        for alias in aliases:
            forms |= _alias_variants(alias)
        if not forms:
            return

        existing_keys = {
            self.alias_to_key[form] for form in forms if form in self.alias_to_key
        }
        if existing_keys:
            key = sorted(existing_keys)[0]
            group = self.groups[key]
            for other_key in sorted(existing_keys - {key}):
                other = self.groups.pop(other_key, None)
                if other is None:
                    continue
                group.aliases |= other.aliases
                for alias in other.aliases:
                    self.alias_to_key[alias] = key
                for other_field, other_values in other.fields.items():
                    target_values = group.fields.setdefault(other_field, {})
                    for other_value, other_hits in other_values.items():
                        target_values.setdefault(other_value, []).extend(other_hits)
        else:
            key = _snake_case(aliases[0])
            group = _EntityGroup(key=key, label=label or key)
            self.groups[key] = group

        group.aliases |= forms
        for form in forms:
            self.alias_to_key[form] = group.key
        group.add(field_name, value, hit)


def _collect_json_numeric(rel: str, text: str, index: _EntityIndex) -> None:
    data = _parse_json_text(text)
    if data is None:
        return
    locator = _JSONLineIndex(text)
    file_stem = Path(rel).stem

    def walk(
        value: Any,
        parent_key: str | None,
        inherited_aliases: list[str] | None,
        inherited_label: str | None,
    ) -> None:
        if isinstance(value, dict):
            explicit: list[str] = []
            for key in _ENTITY_KEYS:
                raw = value.get(key)
                if isinstance(raw, str) and raw.strip():
                    explicit.append(raw.strip())
            label = None
            raw_name = value.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                label = raw_name.strip()
            elif explicit:
                label = explicit[0]

            aliases = list(explicit)
            if aliases:
                if (
                    parent_key
                    and not _is_generic_container_key(parent_key)
                    and parent_key not in aliases
                ):
                    aliases.append(parent_key)
            elif inherited_aliases:
                aliases = list(inherited_aliases)
            elif parent_key and not _is_generic_container_key(parent_key):
                aliases = [parent_key]
            meaningful_aliases = list(aliases)
            if not aliases:
                aliases = [file_stem]
            if label is None:
                if inherited_label:
                    label = inherited_label
                elif parent_key and not _is_generic_container_key(parent_key):
                    label = parent_key
                else:
                    label = aliases[0]

            numeric_fields: list[tuple[str, str, Any]] = []
            for key, raw in value.items():
                if not _is_number(raw):
                    continue
                canonical = _canonical_field(str(key))
                if _is_ignored_numeric_field(canonical):
                    continue
                numeric_fields.append((str(key), canonical, raw))

            for raw_key, canonical, raw_value in numeric_fields:
                evidence = locator.field_evidence(raw_key, raw_value)
                if evidence is None:
                    continue
                start_line, end_line, quote = evidence
                hit = _NumericHit(
                    path=rel,
                    start_line=start_line + 1,
                    end_line=end_line + 1,
                    quote=quote,
                    value=float(raw_value),
                    display=str(raw_value),
                )
                index.add(aliases, label, canonical, float(raw_value), hit)

            for key, child in value.items():
                if isinstance(child, (dict, list)):
                    walk(
                        child,
                        str(key),
                        meaningful_aliases or None,
                        label if meaningful_aliases else None,
                    )
        elif isinstance(value, list):
            for item in value:
                walk(item, parent_key, inherited_aliases, inherited_label)

    walk(data, None, None, None)


def _nearest_number_near_field(
    line: str, field_matches: list[re.Match[str]]
) -> tuple[float, str] | None:
    numbers = list(_NUMBER_RE.finditer(line))
    if not numbers:
        return None

    def distance(number: re.Match[str]) -> int:
        best: int | None = None
        for field_match in field_matches:
            if number.end() <= field_match.start():
                gap = field_match.start() - number.end()
            elif number.start() >= field_match.end():
                gap = number.start() - field_match.end()
            else:
                gap = 0
            best = gap if best is None else min(best, gap)
        return best or 0

    number = min(numbers, key=distance)
    return float(number.group(1)), number.group(1)


def _collect_prose_numeric(files: dict[str, str], index: _EntityIndex) -> None:
    prose_files = [
        (rel, text)
        for rel, text in sorted(files.items())
        if Path(rel).suffix.lower() in {".md", ".txt"}
    ]
    for group in list(index.groups.values()):
        entity_pattern = _alias_regex(group.aliases)
        if entity_pattern is None:
            continue
        field_patterns = {
            field_name: pattern
            for field_name in group.fields
            if (pattern := _alias_regex(_field_alias_forms(field_name))) is not None
        }
        if not field_patterns:
            continue
        for rel, text in prose_files:
            for line_number, line in enumerate(text.splitlines(), start=1):
                if not entity_pattern.search(line):
                    continue
                for field_name, field_pattern in field_patterns.items():
                    matches = list(field_pattern.finditer(line))
                    if not matches:
                        continue
                    extracted = _nearest_number_near_field(line, matches)
                    if extracted is None:
                        continue
                    numeric_value, display = extracted
                    hit = _NumericHit(
                        path=rel,
                        start_line=line_number,
                        end_line=line_number,
                        quote=line.strip(),
                        value=numeric_value,
                        display=display,
                    )
                    group.add(field_name, numeric_value, hit)


def _numeric_conflicts(index: _EntityIndex) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for group in sorted(index.groups.values(), key=lambda item: item.key):
        for field_name, values in sorted(group.fields.items()):
            if len(values) < 2:
                continue
            sorted_values = sorted(values.items())
            evidence: list[dict[str, Any]] = []
            displays: list[str] = []
            for _, hits in sorted_values:
                if not hits:
                    continue
                hit = hits[0]
                displays.append(hit.display)
                evidence.append(
                    {
                        "path": hit.path,
                        "start_line": hit.start_line,
                        "end_line": hit.end_line,
                        "quote": hit.quote,
                    }
                )
                if len(evidence) >= 4:
                    break
            if len(evidence) < 2:
                continue
            field_label = field_name.replace("_", " ")
            findings.append(
                {
                    "id": f"SCAN-NUM-{len(findings) + 1:02d}",
                    "category": "numeric_mismatch",
                    "severity": "medium",
                    "summary": (
                        f"{group.label} has conflicting {field_label} values: "
                        + ", ".join(displays)
                        + "."
                    ),
                    "suggestion": (
                        f"Align the {field_label} value for {group.label} across the cited files."
                    ),
                    "evidence": evidence,
                }
            )
    return findings


def _clean_reference(raw: Any) -> str:
    value = str(raw).strip()
    if len(value) >= 2 and value[0] == "<" and value[-1] == ">":
        value = value[1:-1].strip()
    if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
        value = value[1:-1].strip()
    return value


def _reference_core(raw: Any) -> str:
    value = _clean_reference(raw).replace("\\", "/")
    return value.split("#", 1)[0].split("?", 1)[0].strip()


def _is_relative_reference(value: str) -> bool:
    if not value or value.startswith(("/", "#", "~")):
        return False
    if "://" in value or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value):
        return False
    if any(character.isspace() for character in value):
        return False
    if any(character in value for character in "{}<>*$"):
        return False
    return True


def _looks_like_relative_path(raw: Any) -> bool:
    core = _reference_core(raw)
    if not _is_relative_reference(core):
        return False
    if Path(core).suffix.lower() not in _SCAN_REFERENCE_SUFFIXES:
        return False
    first_segment = core.split("/", 1)[0]
    if "/" in core and re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", first_segment):
        tld = first_segment.rsplit(".", 1)[-1].lower()
        if tld in {"com", "org", "net", "io", "dev", "cn", "co", "tv", "me", "local", "internal"}:
            return False
    return True


def _reference_exists(root: Path, source_rel: str, candidate: str) -> bool:
    core = _reference_core(candidate)
    if not core:
        return True
    root_resolved = root.resolve()
    target_rel = Path(core)
    if target_rel.is_absolute():
        return False
    for base in (root_resolved / Path(source_rel).parent, root_resolved):
        try:
            target = (base / target_rel).resolve()
            target.relative_to(root_resolved)
        except (OSError, RuntimeError, ValueError):
            continue
        if target.exists():
            return True
    return False


def _extract_markdown_references(text: str) -> list[tuple[int, str, str]]:
    references: list[tuple[int, str, str]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        candidates: list[str] = []
        for pattern in (
            _MARKDOWN_LINK_RE,
            _MARKDOWN_REF_DEF_RE,
            _INLINE_CODE_RE,
            _BARE_PATH_RE,
        ):
            candidates.extend(match.group(1) for match in pattern.finditer(line))
        seen: set[str] = set()
        for raw in candidates:
            candidate = _clean_reference(raw)
            if candidate in seen:
                continue
            seen.add(candidate)
            if not _looks_like_relative_path(candidate):
                continue
            references.append((line_number, line.strip(), candidate))
    return references


def _extract_json_references(data: Any, locator: _JSONLineIndex) -> list[tuple[int, str, str]]:
    references: list[tuple[int, str, str]] = []
    seen: set[str] = set()

    def add(raw: Any) -> None:
        candidate = _clean_reference(raw)
        if not candidate or candidate in seen:
            return
        if not _looks_like_relative_path(candidate):
            return
        found = locator.locate_value(candidate)
        if found is None:
            return
        line_number, quote = found
        seen.add(candidate)
        references.append((line_number, quote, candidate))

    def check_string(raw: str) -> None:
        add(raw)
        for match in _BARE_PATH_RE.finditer(raw):
            add(match.group(1))

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                check_string(key)
                walk(child)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            check_string(value)

    walk(data)
    return references


def _scan_dangling_references(root: Path, files: dict[str, str]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for rel, text in sorted(files.items()):
        suffix = Path(rel).suffix.lower()
        if suffix == ".json":
            data = _parse_json_text(text)
            if data is None:
                continue
            references = _extract_json_references(data, _JSONLineIndex(text))
        elif suffix == ".md":
            references = _extract_markdown_references(text)
        else:
            continue
        for line_number, quote, candidate in references:
            if _reference_exists(root, rel, candidate):
                continue
            core = _reference_core(candidate)
            key = posixpath.normpath(core)
            if key in {"", "."}:
                continue
            bucket = grouped.setdefault(key, {"target": core, "evidence": []})
            evidence = {
                "path": rel,
                "start_line": line_number,
                "end_line": line_number,
                "quote": quote,
            }
            if evidence not in bucket["evidence"]:
                bucket["evidence"].append(evidence)

    findings: list[dict[str, Any]] = []
    for _, bucket in sorted(grouped.items()):
        evidence = bucket["evidence"][:4]
        if not evidence:
            continue
        findings.append(
            {
                "id": f"SCAN-REF-{len(findings) + 1:02d}",
                "category": "dangling_reference",
                "severity": "high",
                "summary": (
                    f"Referenced relative file does not exist: {bucket['target']}."
                ),
                "suggestion": "Add the referenced file to the repository or fix the path.",
                "evidence": evidence,
            }
        )
    return findings


def _scan_custom_repo(root: Path, files: dict[str, str]) -> list[dict[str, Any]]:
    entity_index = _EntityIndex()
    for rel, text in sorted(files.items()):
        if Path(rel).suffix.lower() == ".json":
            _collect_json_numeric(rel, text, entity_index)
    _collect_prose_numeric(files, entity_index)
    return _numeric_conflicts(entity_index) + _scan_dangling_references(root, files)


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

    Harness runs walk a fixed investigation script for the bundled sample
    repository, then return the planted findings plus three citations that do
    not match the files. Baseline runs only report a finding when every cited
    quote is still present in the stuffed prompt, which is how truncation
    shows up as missed bugs.

    For arbitrary uploads it lists the directory, reads the first few files,
    and emits lightweight deterministic scan results: obvious numeric conflicts
    and literal relative paths that do not exist. It never pretends that the
    sample fixtures exist and never raises for a missing sample file.

    This mock checks the pipeline. It is not a measurement of a real model.
    """

    def __init__(self, repo_root: str | Path) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.toolchain = RepoToolchain(self.repo_root)
        self._files = _load_text_files(self.repo_root)
        self._sample_mode = _has_sample_fixtures(self._files)
        self._custom_read_plan = (
            [] if self._sample_mode else _custom_read_plan(self._files)
        )
        self._custom_conflicts: list[dict[str, Any]] = []
        if not self._sample_mode:
            try:
                self._custom_conflicts = _scan_custom_repo(self.repo_root, self._files)
            except Exception:
                # The mock is also the offline fallback for arbitrary uploads.
                # A malformed or surprising file must not turn a demo into a 500.
                self._custom_conflicts = []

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
        if self._sample_mode:
            if any(
                "duplicate tool call" in str(m.get("content") or "")
                for m in tool_results[-1:]
            ):
                return LLMResponse(content=self._final_json(include_hallucinations=True))
            index = len(tool_results)
            if index < len(_SCRIPT):
                name, arguments = _SCRIPT[index]
                return LLMResponse(
                    tool_calls=[ToolCall(id=f"mock_{index}", name=name, arguments=dict(arguments))]
                )
            return LLMResponse(content=self._final_json(include_hallucinations=True))

        if any(
            "duplicate tool call" in str(m.get("content") or "")
            for m in tool_results[-1:]
        ):
            return LLMResponse(content=self._final_json(include_hallucinations=False))
        index = len(tool_results)
        if index == 0:
            return LLMResponse(
                tool_calls=[ToolCall(id="mock_0", name="list_files", arguments={})]
            )
        read_index = index - 1
        if read_index < len(self._custom_read_plan):
            path, end_line = self._custom_read_plan[read_index]
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=f"mock_{index}",
                        name="read_lines",
                        arguments={
                            "path": path,
                            "start_line": 1,
                            "end_line": end_line,
                        },
                    )
                ]
            )
        return LLMResponse(content=self._final_json(include_hallucinations=False))

    def _baseline_turn(self, messages: list[dict[str, Any]]) -> LLMResponse:
        prompt = "\n".join(str(m.get("content") or "") for m in messages)
        if not self._sample_mode:
            reported = [
                payload
                for payload in self._custom_conflicts
                if all(item["quote"] in prompt for item in payload["evidence"])
            ]
            return LLMResponse(content=json.dumps({"conflicts": reported}, ensure_ascii=False))

        reported = []
        for finding in _FINDINGS:
            payload = _finding_payload(self.repo_root, finding)
            if payload is not None and all(item["quote"] in prompt for item in payload["evidence"]):
                reported.append(payload)
        if reported:
            reported.extend(_hallucinations())
        return LLMResponse(content=json.dumps({"conflicts": reported}, ensure_ascii=False))

    def _final_json(self, include_hallucinations: bool) -> str:
        if not self._sample_mode:
            return json.dumps({"conflicts": self._custom_conflicts}, ensure_ascii=False)

        reported = []
        for finding in _FINDINGS:
            payload = _finding_payload(self.repo_root, finding)
            if payload is not None:
                reported.append(payload)
        if include_hallucinations and reported:
            reported.extend(_hallucinations())
        return json.dumps({"conflicts": reported}, ensure_ascii=False)
