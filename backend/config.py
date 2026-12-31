from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

APP_NAME = "myfilecabinet"
ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DIR = Path(os.environ.get("BRIEFCASE_DATA_DIR", str(ROOT_DIR / "data")))
BIN_DIR = Path(os.environ.get("BRIEFCASE_BIN_DIR", str(ROOT_DIR / "bin" / "llama")))
MODELS_DIR = Path(os.environ.get("BRIEFCASE_MODELS_DIR", str(BIN_DIR / "models")))
MODEL_CATALOG_PATH = Path(os.environ.get("BRIEFCASE_MODEL_CATALOG", str(BACKEND_DIR / "hardware" / "model_catalog.json")))
EVAL_DIR = Path(os.environ.get("BRIEFCASE_EVAL_DIR", str(DATA_DIR / "eval")))

DEFAULT_HOST = os.environ.get("BRIEFCASE_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("BRIEFCASE_PORT", "8000"))

SQLITE_DB_PATH = Path(os.environ.get("BRIEFCASE_SQLITE_PATH", str(DATA_DIR / "state.db")))
LANCEDB_DIR = Path(os.environ.get("BRIEFCASE_LANCEDB_DIR", str(DATA_DIR / "lancedb_data")))
DUCKDB_PATH = Path(os.environ.get("BRIEFCASE_DUCKDB_PATH", str(DATA_DIR / "tabular.duckdb")))

LOG_DIR = Path(os.environ.get("BRIEFCASE_LOG_DIR", str(DATA_DIR / "logs")))
LOG_LEVEL = os.environ.get("BRIEFCASE_LOG_LEVEL", "INFO")

WATCHDOG_POLL_SECONDS = int(os.environ.get("BRIEFCASE_WATCHDOG_POLL_SECONDS", "3"))

CONFIG_PATH = Path(os.environ.get("BRIEFCASE_CONFIG", str(ROOT_DIR / "app_config.json")))

_DEFAULT_SETTINGS: dict[str, Any] = {
    "force_onboarding_on_launch": False,
    "test_case_selection": False,
    "verification_mode": "enforce",
    "verification_llm_timeout_s": 20.0,
    "verification_max_evidence_chars": 8000,
}

_OS_ALIASES = {
    "win": "windows",
    "win32": "windows",
    "windows": "windows",
    "pc": "windows",
    "darwin": "macos",
    "mac": "macos",
    "macos": "macos",
    "osx": "macos",
    "linux": "linux",
}


def normalize_profile(value: str | None) -> str | None:
    raw = (value or "").strip().lower()
    if raw in {"dev", "development", "debug"}:
        return "dev"
    if raw in {"build", "prod", "production", "release"}:
        return "build"
    return None


def normalize_os(value: str | None = None) -> str:
    raw = (value or platform.system() or "linux").strip().lower()
    if raw in _OS_ALIASES:
        return _OS_ALIASES[raw]
    if raw.startswith("win"):
        return "windows"
    if raw.startswith("darwin") or raw.startswith("mac"):
        return "macos"
    return "linux"


def current_profile() -> str:
    env_profile = normalize_profile(os.environ.get("BRIEFCASE_PROFILE") or os.environ.get("BRIEFCASE_MODE"))
    if env_profile:
        return env_profile
    if getattr(sys, "frozen", False):
        return "build"
    return "dev"


def current_os_key() -> str:
    return normalize_os(platform.system())


def read_config(path: Path | None = None) -> dict[str, Any]:
    target = path or CONFIG_PATH
    try:
        with target.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def resolve_config(
    data: dict[str, Any] | None = None,
    *,
    profile: str | None = None,
    os_key: str | None = None,
) -> dict[str, Any]:
    raw = read_config() if data is None else data
    prof = normalize_profile(profile) or current_profile()
    os_name = normalize_os(os_key) if os_key else current_os_key()

    effective: dict[str, Any] = dict(_DEFAULT_SETTINGS)

    profile_section = raw.get(prof) if isinstance(raw, dict) else None
    os_overrides = profile_section.get("os") if isinstance(profile_section, dict) else None
    if isinstance(profile_section, dict):
        effective.update({k: v for k, v in profile_section.items() if k != "os"})

    os_section = raw.get("os") if isinstance(raw, dict) else None
    if isinstance(os_section, dict) and isinstance(os_section.get(os_name), dict):
        effective.update({k: v for k, v in os_section[os_name].items() if k != "os"})

    if isinstance(os_overrides, dict) and isinstance(os_overrides.get(os_name), dict):
        effective.update(os_overrides[os_name])

    env_force = os.environ.get("BRIEFCASE_FORCE_ONBOARDING")
    if env_force is not None:
        effective["force_onboarding_on_launch"] = _as_bool(env_force)
    env_test_cases = os.environ.get("BRIEFCASE_TEST_CASE_SELECTION")
    if env_test_cases is not None:
        effective["test_case_selection"] = _as_bool(env_test_cases)
    env_verification = os.environ.get("BRIEFCASE_VERIFICATION_MODE")
    if env_verification is not None:
        effective["verification_mode"] = env_verification
    env_verification_timeout = os.environ.get("BRIEFCASE_VERIFICATION_TIMEOUT_S")
    if env_verification_timeout is not None:
        effective["verification_llm_timeout_s"] = env_verification_timeout
    env_verification_chars = os.environ.get("BRIEFCASE_VERIFICATION_MAX_EVIDENCE_CHARS")
    if env_verification_chars is not None:
        effective["verification_max_evidence_chars"] = env_verification_chars

    effective["force_onboarding_on_launch"] = _as_bool(effective.get("force_onboarding_on_launch", False))
    effective["test_case_selection"] = _as_bool(effective.get("test_case_selection", False))
    verify_mode = str(effective.get("verification_mode", "enforce")).strip().lower()
    effective["verification_mode"] = verify_mode if verify_mode in {"off", "shadow", "enforce"} else "enforce"
    try:
        effective["verification_llm_timeout_s"] = float(effective.get("verification_llm_timeout_s", 20.0))
    except Exception:
        effective["verification_llm_timeout_s"] = 20.0
    try:
        effective["verification_max_evidence_chars"] = int(effective.get("verification_max_evidence_chars", 8000))
    except Exception:
        effective["verification_max_evidence_chars"] = 8000

    return {"profile": prof, "os": os_name, **effective}


RUNTIME_CONFIG = resolve_config()
PROFILE = str(RUNTIME_CONFIG["profile"])
OS_KEY = str(RUNTIME_CONFIG["os"])
FORCE_ONBOARDING_ON_LAUNCH = bool(RUNTIME_CONFIG.get("force_onboarding_on_launch", False))
TEST_CASE_SELECTION = bool(RUNTIME_CONFIG.get("test_case_selection", False))
VERIFICATION_MODE = str(RUNTIME_CONFIG.get("verification_mode", "enforce"))


def effective_config() -> dict[str, Any]:
    return dict(RUNTIME_CONFIG)


DATA_DIR.mkdir(parents=True, exist_ok=True)
BIN_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
