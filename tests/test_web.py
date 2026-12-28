from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from lorelint.llm import LLMResponse  # noqa: E402
from lorelint.web import create_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client():
    with TestClient(create_app(ROOT)) as test_client:
        yield test_client


def test_web_index_is_served_by_fastapi(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "LoreLint" in response.text
    assert 'id="repo-select"' in response.text
    assert (
        "<title>LoreLint — AI Lore &amp; Balance Consistency Linter for Indie Game Studios</title>"
        in response.text
    )
    assert "LoreLint — AI Lore & Balance Consistency Linter for Indie Game Studios" in response.text
    assert "https://github.com/ame-neko-L/lorelint" in response.text
    assert "Audit Your Files" in response.text
    assert "Try Benchmark Demo" in response.text
    assert "Audit Your Game Repo" in response.text
    assert "Benchmark Compare" in response.text
    assert "Cross-File Lore & Numeric Checks" in response.text
    assert "Hard Evidence Verifier (Zero Hallucination)" in response.text
    assert "CLI & CI Workflow Ready" in response.text
    assert "Open Source CLI Free" in response.text
    assert "Cloud Hosted Beta" in response.text
    assert "Duplicate-call breaker" in response.text
    assert "Rejected by EvidenceVerifier" in response.text
    assert re.search(r"[\u4e00-\u9fff]", response.text) is None


def test_web_config_exposes_sample_repo_and_mock_default(client: TestClient) -> None:
    config = client.get("/api/config").json()
    assert config["default_repo"] == "sample_game_repo"
    assert any(repo["id"] == "sample_game_repo" for repo in config["repos"])
    assert config["default_client"] == "mock"
    assert config["default_verifier"] is True
    assert {item["id"] for item in config["clients"]} == {"mock", "real"}


def test_web_default_run_uses_mock_and_verifier(client: TestClient) -> None:
    response = client.post("/api/run", json={})
    assert response.status_code == 200
    payload = response.json()
    report = payload["report"]
    assert payload["meta"]["client"] == "mock"
    assert report["mode"] == "harness_with_verifier"
    assert report["verifier_enabled"] is True
    assert len(report["reported_before_verification"]) == 19
    assert len(report["conflicts"]) == 16
    assert len(report["rejected"]) == 3
    assert report["trace"]
    assert report["trace"][0]["name"] == "list_files"
    for item in report["trace"]:
        assert {"step", "name", "arguments", "truncated", "duplicate"} <= set(item)


def test_web_run_can_disable_verifier(client: TestClient) -> None:
    report = client.post("/api/run", json={"verifier": False}).json()["report"]
    assert report["mode"] == "harness_no_verifier"
    assert len(report["conflicts"]) == 19
    assert report["rejected"] == []
    assert report["verification"]["rejected"] == 3


def test_web_run_can_use_baseline(client: TestClient) -> None:
    report = client.post("/api/run", json={"mode": "baseline"}).json()["report"]
    assert report["mode"] == "full_context_baseline"
    assert report["trace"] == []
    assert any("truncated" in note for note in report["notes"])


def test_web_compare_runs_baseline_and_harness(client: TestClient) -> None:
    data = client.post(
        "/api/compare",
        json={"repo": "sample_game_repo", "client": "mock", "verifier": True},
    ).json()
    assert data["baseline"]["mode"] == "full_context_baseline"
    assert data["harness"]["mode"] == "harness_with_verifier"
    assert data["ground_truth_available"] is True
    assert data["scores"]["baseline"]["recall"] < data["scores"]["harness"]["recall"]


def test_web_real_client_without_key_returns_clear_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LORELINT_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = client.post("/api/run", json={"client": "real"})
    assert response.status_code == 400
    assert "API key" in response.json()["detail"]


def test_web_rejects_unknown_repository_ids(client: TestClient) -> None:
    response = client.post("/api/run", json={"repo": "../sample_game_repo"})
    assert response.status_code == 404
    assert "unknown repository" in response.json()["detail"]


def _zip_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return buffer.getvalue()


def test_web_upload_audit_accepts_multiple_setting_files(client: TestClient) -> None:
    response = client.post(
        "/api/upload-audit",
        files=[
            (
                "files",
                ("world.md", b"The Lantern Keeper's cooldown is 2 turns.\n", "text/markdown"),
            ),
            ("files", ("skills.json", b'{"cooldown": 4}\n', "application/json")),
        ],
        data={"mode": "harness", "verifier": "true", "client": "mock"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["meta"]["source"] == "upload"
    assert payload["meta"]["files"] == 2
    assert payload["meta"]["zip"] is False
    assert payload["meta"]["bytes"] == len(
        b"The Lantern Keeper's cooldown is 2 turns.\n"
    ) + len(b'{"cooldown": 4}\n')
    assert payload["report"]["repo"] == "uploaded"
    assert payload["report"]["conflicts"] == []
    assert payload["report"]["rejected"] == []
    assert any("Offline mock mode" in note for note in payload["report"]["notes"])


def test_web_upload_audit_accepts_zip_bundle(client: TestClient) -> None:
    archive = _zip_bytes(
        [
            ("docs/world.md", b"Cooldown rules live in two places.\n"),
            ("data/skills.json", b'{"cooldown": 4}\n'),
        ]
    )
    response = client.post(
        "/api/upload-audit",
        files={"files": ("bundle.zip", archive, "application/zip")},
        data={"mode": "harness", "verifier": "true", "client": "mock"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["meta"]["zip"] is True
    assert payload["meta"]["files"] == 2
    assert payload["meta"]["bytes"] == len(b"Cooldown rules live in two places.\n") + len(
        b'{"cooldown": 4}\n'
    )


def test_web_upload_audit_rejects_bad_suffix(client: TestClient) -> None:
    response = client.post(
        "/api/upload-audit",
        files={"files": ("notes.exe", b"not a setting file", "application/octet-stream")},
        data={"client": "mock"},
    )
    assert response.status_code == 400
    assert "unsupported file type" in response.json()["detail"]


def test_web_upload_audit_rejects_path_traversal_in_zip(client: TestClient) -> None:
    archive = _zip_bytes([("../evil.md", b"should not be written\n")])
    response = client.post(
        "/api/upload-audit",
        files={"files": ("bundle.zip", archive, "application/zip")},
        data={"client": "mock"},
    )
    assert response.status_code == 400
    assert "unsafe file path" in response.json()["detail"]


def test_web_upload_audit_rejects_absolute_path(client: TestClient) -> None:
    response = client.post(
        "/api/upload-audit",
        files={"files": ("/tmp/evil.md", b"should not be written\n", "text/markdown")},
        data={"client": "mock"},
    )
    assert response.status_code == 400
    assert "unsafe file path" in response.json()["detail"]


def test_web_upload_audit_does_not_send_server_key_to_custom_base_url(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LORELINT_API_KEY", "server-secret-should-not-leak")
    response = client.post(
        "/api/upload-audit",
        files={"files": ("world.md", b"cooldown 2\n", "text/markdown")},
        data={
            "client": "real",
            "base_url": "https://example.invalid/v1",
        },
    )
    assert response.status_code == 400
    assert "custom base_url requires a BYOK api_key" in response.json()["detail"]
    assert "server-secret-should-not-leak" not in response.text


def test_web_upload_audit_passes_byok_options_to_real_client(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[dict[str, str | None]] = []

    class FakeClient:
        def __init__(
            self,
            base_url: str | None = None,
            api_key: str | None = None,
            model: str | None = None,
            timeout: float = 120.0,
        ) -> None:
            self.api_key = api_key
            self.base_url = base_url
            self.model = model
            self.timeout = timeout
            captured.append(
                {
                    "base_url": base_url,
                    "api_key": api_key,
                    "model": model,
                }
            )

        def complete(self, messages, tools=None) -> LLMResponse:
            return LLMResponse(content='{"conflicts": []}')

    monkeypatch.setattr("lorelint.web.OpenAICompatibleClient", FakeClient)
    response = client.post(
        "/api/upload-audit",
        files={"files": ("world.md", b"cooldown 2\n", "text/markdown")},
        data={
            "client": "real",
            "base_url": "https://example.test/v1",
            "api_key": "byok-test-secret",
            "model": "test-model",
        },
    )
    assert response.status_code == 200, response.text
    assert captured == [
        {
            "base_url": "https://example.test/v1",
            "api_key": "byok-test-secret",
            "model": "test-model",
        }
    ]
    assert "byok-test-secret" not in response.text


def test_web_upload_audit_redacts_byok_key_from_model_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingClient:
        def __init__(
            self,
            base_url: str | None = None,
            api_key: str | None = None,
            model: str | None = None,
            timeout: float = 120.0,
        ) -> None:
            self.api_key = api_key
            self.base_url = base_url
            self.model = model
            self.timeout = timeout

        def complete(self, messages, tools=None) -> LLMResponse:
            raise RuntimeError("provider rejected byok-error-secret")

    monkeypatch.setattr("lorelint.web.OpenAICompatibleClient", FailingClient)
    response = client.post(
        "/api/upload-audit",
        files={"files": ("world.md", b"cooldown 2\n", "text/markdown")},
        data={
            "client": "real",
            "base_url": "https://example.test/v1",
            "api_key": "byok-error-secret",
            "model": "test-model",
        },
    )
    assert response.status_code == 400
    assert "provider rejected [redacted]" in response.json()["detail"]
    assert "byok-error-secret" not in response.text


def test_web_upload_audit_mock_scans_custom_files(client: TestClient) -> None:
    world = (
        b"# Ember Isles\n\n"
        b"The Ember Sword's cooldown is 2 turns in the old manual.\n\n"
        b"See [the manifest](data/missing.json).\n"
    )
    skills = (
        b'{"skills": [{"id": "ember_sword", "name": "Ember Sword", "cooldown": 5}]}\n'
    )
    response = client.post(
        "/api/upload-audit",
        files=[
            ("files", ("world.md", world, "text/markdown")),
            ("files", ("skills.json", skills, "application/json")),
        ],
        data={"mode": "harness", "verifier": "true", "client": "mock"},
    )
    assert response.status_code == 200, response.text
    assert "FileNotFoundError" not in response.text
    assert "RuntimeError" not in response.text
    report = response.json()["report"]
    assert report["trace"][0]["name"] == "list_files"
    assert any(item["name"] == "read_lines" for item in report["trace"])
    assert report["rejected"] == []
    assert {item["category"] for item in report["conflicts"]} == {
        "numeric_mismatch",
        "dangling_reference",
    }
    for conflict in report["conflicts"]:
        assert conflict["evidence"]
        for evidence in conflict["evidence"]:
            assert evidence["path"] in {"world.md", "skills.json"}
            assert evidence["start_line"] >= 1
            assert evidence["end_line"] >= evidence["start_line"]
            assert evidence["quote"].strip()

    baseline_response = client.post(
        "/api/upload-audit",
        files=[
            ("files", ("world.md", world, "text/markdown")),
            ("files", ("skills.json", skills, "application/json")),
        ],
        data={"mode": "baseline", "verifier": "true", "client": "mock"},
    )
    assert baseline_response.status_code == 200, baseline_response.text
    baseline = baseline_response.json()["report"]
    assert baseline["mode"] == "full_context_baseline"
    assert {item["category"] for item in baseline["conflicts"]} == {
        "numeric_mismatch",
        "dangling_reference",
    }
