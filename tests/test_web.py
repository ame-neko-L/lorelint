from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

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
    assert "重复调用熔断" in response.text
    assert "被 EvidenceVerifier 拒绝的引用" in response.text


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
