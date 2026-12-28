"""FastAPI product demo for the LoreLint audit harness.

The core CLI stays standard-library only. FastAPI, uvicorn, and
python-multipart are optional dependencies installed through the ``web``
extra; this module is imported lazily by ``python -m lorelint web``.
"""

from __future__ import annotations

import io
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lorelint.evaluate import load_ground_truth, score_report
from lorelint.harness import AgentHarness, FullContextBaseline
from lorelint.llm import MockRuleDrivenClient, OpenAICompatibleClient
from lorelint.models import HarnessConfig, RunReport


_REPOSITORY_MARKERS = ("lore", "data", "design_docs", "dialogue")
_EXCLUDED_TOP_LEVEL = {"src", "tests", "eval", "__pycache__"}
_MAX_UPLOAD_BYTES = 2 * 1024 * 1024
_MAX_UPLOAD_FILES = 50
_UPLOAD_CHUNK_BYTES = 64 * 1024
_ALLOWED_UPLOAD_SUFFIXES = {".md", ".txt", ".json", ".csv", ".yaml"}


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


def _build_client(
    repo_path: Path,
    kind: str,
    real_options: dict[str, str | None] | None = None,
) -> Any:
    if kind == "mock":
        return MockRuleDrivenClient(repo_path)
    options = real_options or {}
    client = OpenAICompatibleClient(
        base_url=options.get("base_url") or None,
        api_key=options.get("api_key") or None,
        model=options.get("model") or None,
    )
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
    real_options: dict[str, str | None] | None = None,
    redact_secret: str | None = None,
) -> RunReport:
    client = _build_client(repo_path, request.client, real_options)
    config = _harness_config(request)
    if mode == "baseline":
        runner = FullContextBaseline(repo_path, client, config)
    else:
        runner = AgentHarness(repo_path, client, config)
    try:
        return runner.run()
    except RuntimeError as exc:
        detail = str(exc)
        if redact_secret:
            detail = detail.replace(redact_secret, "[redacted]")
            raise HTTPException(status_code=400, detail=detail) from None
        raise HTTPException(status_code=400, detail=detail) from exc
    except OSError as exc:
        detail = f"model request failed: {exc}"
        if redact_secret:
            detail = detail.replace(redact_secret, "[redacted]")
            raise HTTPException(status_code=502, detail=detail) from None
        raise HTTPException(status_code=502, detail=detail) from exc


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


def _safe_upload_path(name: str) -> PurePosixPath:
    raw = (name or "").replace("\\", "/").strip()
    if not raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail="file name is empty or invalid")
    if raw.startswith("/") or any(":" in part for part in raw.split("/")):
        raise HTTPException(status_code=400, detail=f"unsafe file path: {name}")
    path = PurePosixPath(raw)
    if not path.parts or any(part == ".." for part in path.parts):
        raise HTTPException(status_code=400, detail=f"unsafe file path: {name}")
    return path


def _require_upload_suffix(path: PurePosixPath) -> None:
    if path.suffix.lower() not in _ALLOWED_UPLOAD_SUFFIXES:
        allowed = ", ".join(sorted(_ALLOWED_UPLOAD_SUFFIXES))
        raise HTTPException(
            status_code=400,
            detail=f"unsupported file type: {path.name}. Use {allowed}.",
        )


async def _read_upload_limited(upload: UploadFile, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail="upload exceeds the 2 MB total limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _write_direct_uploads(
    target_root: Path,
    entries: list[tuple[PurePosixPath, bytes]],
) -> tuple[int, int]:
    root = target_root.resolve()
    total = 0
    for path, content in entries:
        target = (root / path).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"unsafe file path: {path.as_posix()}") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        total += len(content)
    return len(entries), total


def _extract_zip_uploads(target_root: Path, archive_bytes: bytes) -> tuple[int, int]:
    root = target_root.resolve()
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            entries = [
                info
                for info in archive.infolist()
                if not info.is_dir() and not info.filename.endswith("/")
            ]
            if len(entries) > _MAX_UPLOAD_FILES:
                raise HTTPException(
                    status_code=400,
                    detail=f"zip contains more than {_MAX_UPLOAD_FILES} files",
                )
            if not entries:
                raise HTTPException(status_code=400, detail="zip archive contains no supported files")

            seen: set[str] = set()
            total = 0
            for info in entries:
                path = _safe_upload_path(info.filename)
                _require_upload_suffix(path)
                key = path.as_posix().casefold()
                if key in seen:
                    raise HTTPException(
                        status_code=400,
                        detail=f"duplicate file path in zip: {path.as_posix()}",
                    )
                seen.add(key)

                target = (root / path).resolve()
                try:
                    target.relative_to(root)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"unsafe file path in zip: {info.filename}",
                    ) from exc
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("wb") as destination:
                    while True:
                        chunk = source.read(_UPLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > _MAX_UPLOAD_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail="extracted zip exceeds the 2 MB total limit",
                            )
                        destination.write(chunk)
            return len(entries), total
    except HTTPException:
        raise
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="uploaded file is not a valid .zip archive") from exc
    except (RuntimeError, NotImplementedError) as exc:
        raise HTTPException(status_code=400, detail="could not read the uploaded .zip archive") from exc


def _validate_base_url(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(status_code=400, detail="base_url must be an http(s) URL")
    return value


def create_app(project_root: str | Path | None = None) -> FastAPI:
    """Create the demo app rooted at this checkout (or an injected directory)."""

    root = Path(project_root).resolve() if project_root is not None else _project_root()
    app = FastAPI(
        title="LoreLint — AI Lore & Balance Consistency Linter",
        description="Upload game setting files or benchmark the evidence-checked audit harness.",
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
                {"id": "mock", "label": "Offline Mock (same as --mock)", "available": True},
                {
                    "id": "real",
                    "label": "Real model (OpenAI-compatible)",
                    "available": real["available"],
                },
            ],
            "default_client": "mock",
            "default_verifier": True,
            "modes": [
                {"id": "harness", "label": "AgentHarness (tool loop)"},
                {"id": "baseline", "label": "FullContextBaseline (full repo dump)"},
            ],
            "real_client": real,
        }

    @app.post("/api/upload-audit")
    async def upload_audit(
        files: list[UploadFile] = File(...),
        mode: Literal["harness", "baseline"] = Form("harness"),
        verifier: bool = Form(True),
        client: Literal["mock", "real"] = Form("mock"),
        base_url: str | None = Form(None),
        api_key: str | None = Form(None),
        model: str | None = Form(None),
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if not files:
            raise HTTPException(status_code=400, detail="upload at least one file")
        if len(files) > _MAX_UPLOAD_FILES:
            raise HTTPException(
                status_code=400,
                detail=f"upload at most {_MAX_UPLOAD_FILES} files",
            )

        named: list[tuple[PurePosixPath, UploadFile]] = []
        seen: set[str] = set()
        for upload in files:
            path = _safe_upload_path(upload.filename or "")
            key = path.as_posix().casefold()
            if key in seen:
                raise HTTPException(
                    status_code=400,
                    detail=f"duplicate file path: {path.as_posix()}",
                )
            seen.add(key)
            named.append((path, upload))

        has_zip = any(path.suffix.lower() == ".zip" for path, _ in named)
        if has_zip:
            if len(named) != 1:
                raise HTTPException(
                    status_code=400,
                    detail="upload one .zip by itself, or multiple setting files",
                )
        else:
            for path, _ in named:
                _require_upload_suffix(path)

        total_bytes = 0
        read_entries: list[tuple[PurePosixPath, bytes]] = []
        for path, upload in named:
            try:
                content = await _read_upload_limited(
                    upload,
                    _MAX_UPLOAD_BYTES - total_bytes,
                )
            finally:
                await upload.close()
            total_bytes += len(content)
            read_entries.append((path, content))

        real_options: dict[str, str | None] | None = None
        redact_secret: str | None = None
        if client == "real":
            cleaned_key = (api_key or "").strip() or None
            cleaned_base_url = _validate_base_url(base_url)
            if cleaned_base_url and not cleaned_key:
                raise HTTPException(
                    status_code=400,
                    detail="a custom base_url requires a BYOK api_key",
                )
            real_options = {
                "base_url": cleaned_base_url,
                "api_key": cleaned_key,
                "model": (model or "").strip() or None,
            }
            redact_secret = cleaned_key

        with tempfile.TemporaryDirectory(prefix="lorelint-upload-") as temp_dir:
            temp_root = Path(temp_dir)
            if has_zip:
                file_count, extracted_bytes = _extract_zip_uploads(
                    temp_root,
                    read_entries[0][1],
                )
            else:
                file_count, extracted_bytes = _write_direct_uploads(
                    temp_root,
                    read_entries,
                )
            run_request = RunRequest(client=client, verifier=verifier, mode=mode)
            report = await run_in_threadpool(
                _run_report,
                temp_root,
                run_request,
                mode,
                real_options,
                redact_secret,
            )
            report.repo = "uploaded"
            if client == "mock":
                report.notes.append(
                    "Offline mock mode is a deterministic demo; it reports built-in "
                    "fixture matches for the sample repository and a lightweight numeric/path "
                    "scan for uploaded files. Use BYOK for a real audit."
                )
            payload = report.to_dict()

        return {
            "report": payload,
            "meta": {
                "repo": "uploaded",
                "source": "upload",
                "files": file_count,
                "bytes": extracted_bytes,
                "upload_bytes": total_bytes,
                "zip": has_zip,
                "client": client,
                "verifier": verifier,
                "mode": mode,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
            },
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
