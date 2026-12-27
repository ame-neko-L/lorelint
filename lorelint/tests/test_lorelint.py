from __future__ import annotations

import json
from pathlib import Path

from lorelint.cli import main
from lorelint.evaluate import load_ground_truth, score_report
from lorelint.harness import AgentHarness, FullContextBaseline, compact_messages, message_chars
from lorelint.llm import LLMResponse, MockRuleDrivenClient, ToolCall
from lorelint.models import Conflict, Evidence, HarnessConfig
from lorelint.tools import RepoToolchain
from lorelint.verifier import EvidenceVerifier

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "sample_game_repo"


def test_path_traversal_is_blocked(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "ok.md").write_text("hello\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret\n", encoding="utf-8")
    tools = RepoToolchain(repo)
    for bad in ("../secret.txt", "/etc/passwd", "ok.md/../../secret.txt"):
        outcome = tools.dispatch("read_lines", {"path": bad, "start_line": 1, "end_line": 2})
        assert outcome.error
        assert "secret" not in outcome.output or "escapes" in outcome.output or "absolute" in outcome.output
    listed = tools.dispatch("list_files", {"subdir": ".."})
    assert listed.error


def test_tool_output_is_truncated(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "big.md").write_text("\n".join(f"line {i} " + ("x" * 40) for i in range(80)), encoding="utf-8")
    tools = RepoToolchain(repo, output_limit=120)
    outcome = tools.dispatch("read_lines", {"path": "big.md", "start_line": 1, "end_line": 80})
    assert outcome.truncated
    assert outcome.output.endswith("...[truncated]")
    assert len(outcome.output) < 200
    assert tools.telemetry.truncated == 1


def test_duplicate_call_circuit_breaker() -> None:
    class RepeatClient:
        def complete(self, messages, tools=None):
            return LLMResponse(
                tool_calls=[ToolCall(id="same", name="list_files", arguments={})]
            )

    config = HarnessConfig(max_steps=8, max_duplicate_calls=2, verifier_enabled=True)
    report = AgentHarness(REPO, RepeatClient(), config).run()
    assert report.stopped_reason == "duplicate_abort"
    assert report.duplicate_nudges >= 2
    assert any(item.duplicate for item in report.trace)
    executed = [item for item in report.trace if not item.duplicate]
    assert len(executed) == 2


def test_context_budget_trims_old_tool_results() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "tool", "content": "A" * 400},
        {"role": "tool", "content": "B" * 400},
        {"role": "tool", "content": "C" * 40},
    ]
    compacted, count = compact_messages(messages, budget=200, keep_recent_tool_results=1)
    assert count >= 1
    assert message_chars(compacted) <= 200
    joined = "\n".join(str(m.get("content") or "") for m in compacted)
    assert "A" * 50 not in joined


def test_verifier_rejects_bad_citations_and_keeps_valid_ones() -> None:
    tools = RepoToolchain(REPO)
    verifier = EvidenceVerifier(tools)
    valid = Conflict(
        id="ok",
        category="numeric_mismatch",
        severity="medium",
        summary="引火斩冷却不一致",
        evidence=[
            Evidence("dialogue/npc_lantern_keeper.md", 3, 3, "冷却 2 回合"),
            Evidence("data/skills/wick_slash.json", 4, 4, '"cooldown": 4'),
        ],
    )
    bad_quote = Conflict(
        id="bad-quote",
        category="numeric_mismatch",
        severity="low",
        summary="fake",
        evidence=[Evidence("data/skills/wick_slash.json", 4, 4, '"cooldown": 9')],
    )
    bad_line = Conflict(
        id="bad-line",
        category="rule_conflict",
        severity="low",
        summary="wrong line",
        evidence=[Evidence("data/skills/paper_ward.json", 1, 1, '"shield": 12')],
    )
    missing = Conflict(
        id="missing",
        category="dangling_reference",
        severity="low",
        summary="missing file",
        evidence=[Evidence("data/items/moon_paper_seal.json", 1, 1, "moon_paper_seal")],
    )
    result = verifier.verify([valid, bad_quote, bad_line, missing])
    assert [c.id for c in result.verified] == ["ok"]
    assert {item.conflict.id for item in result.rejected} == {"bad-quote", "bad-line", "missing"}
    assert result.summary.rejected == 3


def test_mock_harness_verifier_filters_hallucinations() -> None:
    client = MockRuleDrivenClient(REPO)
    on = AgentHarness(REPO, client, HarnessConfig(verifier_enabled=True)).run()
    off = AgentHarness(REPO, MockRuleDrivenClient(REPO), HarnessConfig(verifier_enabled=False)).run()
    assert on.stopped_reason == "final_answer"
    assert len(on.reported_before_verification) == 19
    assert len(on.conflicts) == 16
    assert len(on.rejected) == 3
    assert len(off.conflicts) == 19
    bugs = load_ground_truth(ROOT / "eval" / "ground_truth.json")
    scored_on = score_report(on, bugs)
    scored_off = score_report(off, bugs)
    assert scored_on["recall"] == 1.0
    assert scored_on["precision"] == 1.0
    assert scored_off["precision"] < scored_on["precision"]


def test_baseline_truncation_misses_later_files() -> None:
    report = FullContextBaseline(REPO, MockRuleDrivenClient(REPO), HarnessConfig()).run()
    assert any("truncated" in note for note in report.notes)
    bugs = load_ground_truth(ROOT / "eval" / "ground_truth.json")
    scored = score_report(report, bugs)
    assert scored["recall"] < 1.0
    assert scored["false_positive"] >= 1


def test_cli_check_and_eval_mock(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    code = main(["check", str(REPO), "--mock", "--out", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert len(payload["conflicts"]) == 16
    eval_out = tmp_path / "eval.json"
    code = main(["eval", "--mock", "--out", str(eval_out)])
    assert code == 0
    results = json.loads(eval_out.read_text(encoding="utf-8"))
    modes = [row["mode"] for row in results["rows"]]
    assert modes == ["full_context_baseline", "harness_no_verifier", "harness_with_verifier"]


def test_sample_repo_has_expected_shape() -> None:
    files = [p for p in REPO.rglob("*") if p.is_file()]
    assert 28 <= len(files) <= 32
    bugs = load_ground_truth(ROOT / "eval" / "ground_truth.json")
    assert len(bugs) == 16
    categories = {bug["category"] for bug in bugs}
    assert categories == {
        "numeric_mismatch",
        "dangling_reference",
        "timeline_contradiction",
        "rule_conflict",
    }
