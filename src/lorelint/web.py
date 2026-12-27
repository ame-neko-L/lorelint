"""Lightweight FastAPI demo for the LoreLint audit harness.

The core CLI stays standard-library only. FastAPI and uvicorn are optional
dependencies installed through the ``web`` extra; this module is imported
lazily by ``python -m lorelint web``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lorelint.evaluate import load_ground_truth, score_report
from lorelint.harness import AgentHarness, FullContextBaseline
from lorelint.llm import MockRuleDrivenClient, OpenAICompatibleClient
from lorelint.models import HarnessConfig, RunReport


_REPOSITORY_MARKERS = ("lore", "data", "design_docs", "dialogue")
_EXCLUDED_TOP_LEVEL = {"src", "tests", "eval", "__pycache__"}


class RunRequest(BaseModel):
    """Options for one harness or baseline run."""

    repo: str | None = None
    client: Literal["mock", "real"] = "mock"
    verifier: bool = True
    mode: Literal["harness", "baseline"] = "harness"
    max_steps: int | None = Field(default=None, ge=1, le=80)
    max_context_chars: int | None = Field(default=None, ge=1_000, le=500_000)


class CompareRequest(BaseModel):
    """Options shared by the baseline and harness runs in a comparison."""

    repo: str | None = None
    client: Literal["mock", "real"] = "mock"
    verifier: bool = True
    max_steps: int | None = Field(default=None, ge=1, le=80)
    max_context_chars: int | None = Field(default=None, ge=1_000, le=500_000)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _discover_repositories(root: Path) -> list[dict[str, str]]:
    """List game repositories that live directly under the project root.

    The demo intentionally exposes discovered directories by id instead of
    accepting arbitrary paths, so a request cannot point the read-only tools
    at another directory on the machine.
    """

    root = root.resolve()
    found: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_dir():
            return
        try:
            resolved.relative_to(root)
        except ValueError:
            return
        seen.add(resolved)
        found.append(resolved)

    sample = root / "sample_game_repo"
    if sample.is_dir():
        add(sample)
    if root.is_dir():
        for child in sorted(root.iterdir(), key=lambda item: item.name.lower()):
            if not child.is_dir():
                continue
            if child.name.startswith(".") or child.name in _EXCLUDED_TOP_LEVEL:
                continue
            if any((child / marker).exists() for marker in _REPOSITORY_MARKERS):
                add(child)

    return [
        {
            "id": path.name,
            "label": path.name,
            "path": path.relative_to(root).as_posix(),
        }
        for path in found
    ]


def _resolve_repository(
    root: Path,
    repositories: list[dict[str, str]],
    repo_id: str | None,
) -> tuple[str, Path]:
    if not repositories:
        raise HTTPException(status_code=404, detail="no game repositories are available")
    if repo_id is None:
        repo_id = repositories[0]["id"]
    choices = {item["id"]: item for item in repositories}
    choice = choices.get(repo_id)
    if choice is None:
        raise HTTPException(status_code=404, detail=f"unknown repository: {repo_id}")
    path = (root / choice["path"]).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="repository path escapes project root") from exc
    if not path.is_dir():
        raise HTTPException(status_code=404, detail=f"repository not found: {repo_id}")
    return repo_id, path


def _client_config() -> dict[str, Any]:
    real = OpenAICompatibleClient()
    return {
        "available": bool(real.api_key),
        "model": real.model,
        "base_url": real.base_url,
        "api_key_configured": bool(real.api_key),
    }


def _build_client(repo_path: Path, kind: str) -> Any:
    if kind == "mock":
        return MockRuleDrivenClient(repo_path)
    client = OpenAICompatibleClient()
    if not client.api_key:
        raise HTTPException(
            status_code=400,
            detail=(
                "real model requires an API key: set LORELINT_API_KEY or "
                "OPENAI_API_KEY, or choose the offline mock client"
            ),
        )
    return client


def _harness_config(request: RunRequest | CompareRequest) -> HarnessConfig:
    config = HarnessConfig(verifier_enabled=request.verifier)
    if request.max_steps is not None:
        config.max_steps = request.max_steps
    if request.max_context_chars is not None:
        config.max_context_chars = request.max_context_chars
    return config


def _run_report(
    repo_path: Path,
    request: RunRequest | CompareRequest,
    mode: str,
) -> RunReport:
    client = _build_client(repo_path, request.client)
    config = _harness_config(request)
    if mode == "baseline":
        runner = FullContextBaseline(repo_path, client, config)
    else:
        runner = AgentHarness(repo_path, client, config)
    try:
        return runner.run()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=502, detail=f"model request failed: {exc}") from exc


def _score_repository(root: Path, repo_path: Path, report: RunReport) -> dict[str, Any] | None:
    if repo_path != (root / "sample_game_repo").resolve():
        return None
    ground_truth = root / "eval" / "ground_truth.json"
    if not ground_truth.is_file():
        return None
    try:
        bugs = load_ground_truth(ground_truth)
        return score_report(report, bugs)
    except Exception:
        # Scoring is an optional side dish; the audit report still works.
        return None


def create_app(project_root: str | Path | None = None) -> FastAPI:
    """Create the demo app rooted at this checkout (or an injected directory)."""

    root = Path(project_root).resolve() if project_root is not None else _project_root()
    app = FastAPI(
        title="LoreLint Web Demo",
        description="Run the evidence-checked game-repository audit from a single page.",
        version="0.1.0",
    )
    index_path = Path(__file__).with_name("static") / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        try:
            html = index_path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail="web UI file is missing") from exc
        return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        repositories = _discover_repositories(root)
        default_repo = repositories[0]["id"] if repositories else None
        real = _client_config()
        return {
            "repos": repositories,
            "default_repo": default_repo,
            "clients": [
                {"id": "mock", "label": "离线 Mock（等价于 --mock）", "available": True},
                {
                    "id": "real",
                    "label": "真实模型（OpenAI 兼容接口）",
                    "available": real["available"],
                },
            ],
            "default_client": "mock",
            "default_verifier": True,
            "modes": [
                {"id": "harness", "label": "AgentHarness（工具循环）"},
                {"id": "baseline", "label": "FullContextBaseline（整库拼接）"},
            ],
            "real_client": real,
        }

    @app.post("/api/run")
    def run(request: RunRequest) -> dict[str, Any]:
        started = time.perf_counter()
        repositories = _discover_repositories(root)
        repo_id, repo_path = _resolve_repository(root, repositories, request.repo)
        report = _run_report(repo_path, request, request.mode)
        return {
            "report": report.to_dict(),
            "meta": {
                "repo": repo_id,
                "client": request.client,
                "verifier": request.verifier,
                "mode": request.mode,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
            },
        }

    @app.post("/api/compare")
    def compare(request: CompareRequest) -> dict[str, Any]:
        started = time.perf_counter()
        repositories = _discover_repositories(root)
        repo_id, repo_path = _resolve_repository(root, repositories, request.repo)
        baseline = _run_report(repo_path, request, "baseline")
        harness = _run_report(repo_path, request, "harness")
        baseline_score = _score_repository(root, repo_path, baseline)
        harness_score = _score_repository(root, repo_path, harness)
        return {
            "baseline": baseline.to_dict(),
            "harness": harness.to_dict(),
            "scores": {
                "baseline": baseline_score,
                "harness": harness_score,
            },
            "ground_truth_available": baseline_score is not None or harness_score is not None,
            "meta": {
                "repo": repo_id,
                "client": request.client,
                "verifier": request.verifier,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
            },
        }

    return app


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "web demo dependencies are missing; install them with: pip install -e '.[web]'"
        ) from exc
    uvicorn.run(create_app(), host=host, port=port)


app = create_app()


if __name__ == "__main__":
    try:
        run_server()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
