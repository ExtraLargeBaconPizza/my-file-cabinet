from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import config as config_module
from backend.api import dev as dev_api
from backend.api import system as system_api


def _config_data() -> dict:
    return {
        "os": {
            "windows": {"test_case_selection": False},
            "macos": {},
            "linux": {},
        },
        "dev": {
            "force_onboarding_on_launch": True,
            "test_case_selection": True,
        },
        "build": {
            "force_onboarding_on_launch": False,
            "test_case_selection": False,
        },
    }


def test_resolve_config_profiles_and_os_overrides(monkeypatch):
    monkeypatch.delenv("BRIEFCASE_FORCE_ONBOARDING", raising=False)
    monkeypatch.delenv("BRIEFCASE_TEST_CASE_SELECTION", raising=False)
    data = _config_data()
    data["dev"]["os"] = {"linux": {"force_onboarding_on_launch": False}}

    dev_windows = config_module.resolve_config(data, profile="dev", os_key="windows")
    assert dev_windows["profile"] == "dev"
    assert dev_windows["os"] == "windows"
    assert dev_windows["force_onboarding_on_launch"] is True
    assert dev_windows["test_case_selection"] is False

    dev_macos = config_module.resolve_config(data, profile="dev", os_key="macos")
    assert dev_macos["force_onboarding_on_launch"] is True
    assert dev_macos["test_case_selection"] is True

    dev_linux = config_module.resolve_config(data, profile="dev", os_key="linux")
    assert dev_linux["force_onboarding_on_launch"] is False
    assert dev_linux["test_case_selection"] is True

    build = config_module.resolve_config(data, profile="build", os_key="linux")
    assert build["force_onboarding_on_launch"] is False
    assert build["test_case_selection"] is False


def test_resolve_config_env_overrides(monkeypatch):
    monkeypatch.setenv("BRIEFCASE_FORCE_ONBOARDING", "0")
    monkeypatch.setenv("BRIEFCASE_TEST_CASE_SELECTION", "false")
    resolved = config_module.resolve_config(_config_data(), profile="dev", os_key="macos")
    assert resolved["force_onboarding_on_launch"] is False
    assert resolved["test_case_selection"] is False


def test_resolve_config_verification_settings(monkeypatch):
    for name in (
        "BRIEFCASE_VERIFICATION_MODE",
        "BRIEFCASE_VERIFICATION_TIMEOUT_S",
        "BRIEFCASE_VERIFICATION_MAX_EVIDENCE_CHARS",
    ):
        monkeypatch.delenv(name, raising=False)
    data = _config_data()
    data["build"]["verification_mode"] = "shadow"
    build = config_module.resolve_config(data, profile="build", os_key="windows")
    assert build["verification_mode"] == "shadow"
    assert build["verification_llm_timeout_s"] == 20.0
    assert build["verification_max_evidence_chars"] == 8000

    monkeypatch.setenv("BRIEFCASE_VERIFICATION_MODE", "enforce")
    monkeypatch.setenv("BRIEFCASE_VERIFICATION_TIMEOUT_S", "12.5")
    monkeypatch.setenv("BRIEFCASE_VERIFICATION_MAX_EVIDENCE_CHARS", "4096")
    overridden = config_module.resolve_config(data, profile="build", os_key="windows")
    assert overridden["verification_mode"] == "enforce"
    assert overridden["verification_llm_timeout_s"] == 12.5
    assert overridden["verification_max_evidence_chars"] == 4096

    data["build"]["verification_mode"] = "bogus"
    monkeypatch.delenv("BRIEFCASE_VERIFICATION_MODE", raising=False)
    invalid = config_module.resolve_config(data, profile="build", os_key="windows")
    assert invalid["verification_mode"] == "enforce"


def test_normalize_profile_and_os():
    assert config_module.normalize_profile("development") == "dev"
    assert config_module.normalize_profile("release") == "build"
    assert config_module.normalize_profile("") is None
    assert config_module.normalize_os("PC") == "windows"
    assert config_module.normalize_os("Darwin") == "macos"
    assert config_module.normalize_os("Linux") == "linux"


def test_load_test_case_domains(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"domains": {"alpha": {"test_cases_file": "alpha/test_cases.json", "description": "Alpha domain"}}}),
        encoding="utf-8",
    )
    alpha = tmp_path / "alpha"
    alpha.mkdir()
    (alpha / "test_cases.json").write_text(
        json.dumps(
            [
                {
                    "id": "alpha-001",
                    "domain": "alpha",
                    "question": "What is alpha?",
                    "answerable": True,
                    "source_dataset": "Unit",
                    "expected_answer": "First",
                    "scoring": "contains",
                    "source_docs": ["docs/a.txt"],
                }
            ]
        ),
        encoding="utf-8",
    )
    beta = tmp_path / "beta"
    beta.mkdir()
    (beta / "test_cases.json").write_text(
        json.dumps([{"id": "beta-001", "question": "What is beta?"}]),
        encoding="utf-8",
    )

    domains = dev_api.load_test_case_domains(tmp_path)
    assert [d["id"] for d in domains] == ["alpha", "beta"]
    assert domains[0]["label"] == "Alpha"
    assert domains[0]["description"] == "Alpha domain"
    assert domains[0]["count"] == 1
    assert domains[0]["cases"][0] == {
        "id": "alpha-001",
        "domain": "alpha",
        "question": "What is alpha?",
        "answerable": True,
        "source_dataset": "Unit",
        "expected_answer": "First",
        "scoring": "contains",
        "source_docs": ["docs/a.txt"],
    }
    assert domains[1]["cases"][0]["domain"] == "beta"


def test_test_case_endpoint_respects_profile_flag(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(dev_api.router)
    client = TestClient(app)

    monkeypatch.setattr(dev_api, "effective_config", lambda: {"test_case_selection": False})
    res = client.get("/api/dev/test-cases")
    assert res.status_code == 404

    monkeypatch.setattr(dev_api, "effective_config", lambda: {"test_case_selection": True})
    monkeypatch.setattr(dev_api, "EVAL_DIR", tmp_path)
    res = client.get("/api/dev/test-cases")
    assert res.status_code == 200
    assert res.json() == {"enabled": True, "domains": []}


def test_grade_test_case_endpoint(tmp_path, monkeypatch):
    alpha = tmp_path / "alpha"
    alpha.mkdir()
    (alpha / "test_cases.json").write_text(
        json.dumps(
            [
                {
                    "id": "alpha-001",
                    "domain": "alpha",
                    "question": "What is alpha?",
                    "expected_answer": "First",
                    "scoring": "contains",
                },
                {
                    "id": "alpha-002",
                    "domain": "alpha",
                    "question": "What is missing?",
                    "expected_answer": "I don't know",
                    "scoring": "abstain",
                },
            ]
        ),
        encoding="utf-8",
    )
    app = FastAPI()
    app.include_router(dev_api.router)
    client = TestClient(app)

    monkeypatch.setattr(dev_api, "effective_config", lambda: {"test_case_selection": False})
    monkeypatch.setattr(dev_api, "EVAL_DIR", tmp_path)
    res = client.post("/api/dev/grade", json={"case_id": "alpha-001", "answer": "First"})
    assert res.status_code == 404

    monkeypatch.setattr(dev_api, "effective_config", lambda: {"test_case_selection": True})
    res = client.post("/api/dev/grade", json={"case_id": "alpha-001", "answer": "The answer is First."})
    assert res.status_code == 200
    assert res.json()["correct"] is True
    assert res.json()["expected_answer"] == "First"

    res = client.post("/api/dev/grade", json={"case_id": "alpha-001", "answer": "Second"})
    assert res.status_code == 200
    assert res.json()["correct"] is False

    res = client.post("/api/dev/grade", json={"case_id": "alpha-002", "answer": "The files do not mention it."})
    assert res.status_code == 200
    assert res.json()["correct"] is True

    res = client.post("/api/dev/grade", json={"case_id": "missing", "answer": "First"})
    assert res.status_code == 404


def test_system_config_endpoint(monkeypatch):
    app = FastAPI()
    app.include_router(system_api.router)
    client = TestClient(app)
    monkeypatch.setattr(system_api, "effective_config", lambda: {"profile": "dev", "os": "windows", "test_case_selection": True})
    res = client.get("/api/system/config")
    assert res.status_code == 200
    assert res.json() == {"profile": "dev", "os": "windows", "test_case_selection": True}
