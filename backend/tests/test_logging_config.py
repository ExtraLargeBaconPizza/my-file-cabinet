from __future__ import annotations

import logging
from pathlib import Path

from backend import logging_config


def _marked_handlers():
    return [h for h in logging.getLogger().handlers if getattr(h, "_myfilecabinet_handler", False)]


def test_configure_logging_writes_rotating_file_and_respects_level(tmp_path: Path):
    try:
        log_path = logging_config.configure_logging(level="WARNING", log_dir=tmp_path)
        assert log_path == tmp_path / "backend.log"
        assert logging_config.is_configured()
        logger = logging.getLogger("backend.test_logging")
        logger.info("hidden info line")
        logger.warning("visible warning line")
        for handler in _marked_handlers():
            handler.flush()
        assert _marked_handlers()
        text = log_path.read_text(encoding="utf-8")
        assert "visible warning line" in text
        assert "hidden info line" not in text
    finally:
        logging_config.reset_logging()


def test_configure_logging_is_idempotent_and_replaces_handlers(tmp_path: Path):
    try:
        logging_config.configure_logging(level="INFO", log_dir=tmp_path)
        logging_config.configure_logging(level="INFO", log_dir=tmp_path)
        assert len(_marked_handlers()) == 2
    finally:
        logging_config.reset_logging()


def test_configure_logging_falls_back_to_stderr_when_file_unavailable(tmp_path: Path):
    blocked = tmp_path / "as_directory"
    blocked.mkdir()
    try:
        logging_config.configure_logging(level="INFO", log_path=blocked)
        handlers = _marked_handlers()
        assert handlers
        assert all(not isinstance(h, logging.FileHandler) for h in handlers)
    finally:
        logging_config.reset_logging()


def test_invalid_log_level_falls_back_to_info(monkeypatch):
    monkeypatch.setenv("BRIEFCASE_LOG_LEVEL", "not-a-level")
    assert logging_config.resolve_log_level() == logging.INFO
    monkeypatch.setenv("BRIEFCASE_LOG_LEVEL", "debug")
    assert logging_config.resolve_log_level() == logging.DEBUG
