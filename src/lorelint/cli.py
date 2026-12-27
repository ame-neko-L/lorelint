"""Command line: python -m lorelint check|eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lorelint.evaluate import load_ground_truth, markdown_table, score_report
from lorelint.harness import AgentHarness, FullContextBaseline
from lorelint.llm import MockRuleDrivenClient, OpenAICompatibleClient
from lorelint.models import HarnessConfig


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_client(repo: Path, mock: bool):
    if mock:
        return MockRuleDrivenClient(repo)
    return OpenAICompatibleClient()


def cmd_check(args: argparse.Namespace) -> int:
    repo = Path(args.repo_path).resolve()
    if not repo.is_dir():
        print(f"repository not found: {repo}", file=sys.stderr)
        return 2
    config = HarnessConfig(verifier_enabled=not args.no_verifier)
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    client = build_client(repo, args.mock)
    report = AgentHarness(repo, client, config).run()
    payload = report.to_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(f"mode: {report.mode}")
    print(f"stopped: {report.stopped_reason}")
    print(f"steps: {report.steps}")
    print(f"conflicts kept: {len(report.conflicts)}")
    print(f"rejected citations: {len(report.rejected)}")
    print(
        "verification: "
        f"checked={report.verification.checked} "
        f"verified={report.verification.verified} "
        f"rejected={report.verification.rejected}"
    )
    for conflict in report.conflicts:
        print(f"- [{conflict.category}] {conflict.id}: {conflict.summary}")
    if args.out:
        print(f"wrote {args.out}")
    return 0


def run_eval(mock: bool, repo: Path, ground_truth: Path, out: Path) -> list[dict]:
    bugs = load_ground_truth(ground_truth)
    rows = []
    reports = {}

    baseline = FullContextBaseline(repo, build_client(repo, mock), HarnessConfig()).run()
    rows.append(score_report(baseline, bugs))
    reports[baseline.mode] = baseline.to_dict()

    no_verifier = AgentHarness(
        repo,
        build_client(repo, mock),
        HarnessConfig(verifier_enabled=False),
    ).run()
    rows.append(score_report(no_verifier, bugs))
    reports[no_verifier.mode] = no_verifier.to_dict()

    with_verifier = AgentHarness(
        repo,
        build_client(repo, mock),
        HarnessConfig(verifier_enabled=True),
    ).run()
    rows.append(score_report(with_verifier, bugs))
    reports[with_verifier.mode] = with_verifier.to_dict()

    table = markdown_table(rows)
    print(table)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"mock": mock, "rows": rows, "reports": reports}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}")
    return rows


def cmd_eval(args: argparse.Namespace) -> int:
    root = project_root()
    repo = Path(args.repo).resolve() if args.repo else root / "sample_game_repo"
    ground_truth = Path(args.ground_truth).resolve() if args.ground_truth else root / "eval" / "ground_truth.json"
    out = Path(args.out).resolve() if args.out else root / "eval" / "last_results.json"
    if not args.mock:
        # Real runs are allowed, but the offline mock is the Phase 1 default path.
        pass
    run_eval(args.mock, repo, ground_truth, out)
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    try:
        from lorelint.web import run_server
    except ImportError:
        print(
            "web demo dependencies are missing; install them with: pip install -e '.[web]'",
            file=sys.stderr,
        )
        return 2
    try:
        run_server(host=args.host, port=args.port)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lorelint", description="Audit game repos for consistency bugs.")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Run the tool-using harness on a repository.")
    check.add_argument("repo_path")
    check.add_argument("--mock", action="store_true", help="Use the deterministic offline client.")
    check.add_argument("--no-verifier", action="store_true", help="Keep citations that fail evidence checks.")
    check.add_argument("--out", help="Write the JSON report to this path.")
    check.add_argument("--max-steps", type=int, default=None)
    check.set_defaults(func=cmd_check)

    ev = sub.add_parser("eval", help="Compare baseline, harness, and harness+verifier.")
    ev.add_argument("--mock", action="store_true", help="Use the deterministic offline client.")
    ev.add_argument("--repo", default=None)
    ev.add_argument("--ground-truth", default=None)
    ev.add_argument("--out", default=None)
    ev.set_defaults(func=cmd_eval)

    web = sub.add_parser("web", help="Serve the lightweight FastAPI demo.")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    web.set_defaults(func=cmd_web)

    args = parser.parse_args(argv)
    return args.func(args)
