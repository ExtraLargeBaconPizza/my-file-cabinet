from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Iterator

_CONDITION = threading.Condition()
_ACTIVE_CHATS = 0


@contextmanager
def chat_priority() -> Iterator[None]:
    """Mark an in-flight chat turn so heavy ingestion work can yield."""
    global _ACTIVE_CHATS
    with _CONDITION:
        _ACTIVE_CHATS += 1
        _CONDITION.notify_all()
    try:
        yield
    finally:
        with _CONDITION:
            _ACTIVE_CHATS = max(0, _ACTIVE_CHATS - 1)
            _CONDITION.notify_all()


def chat_priority_active() -> bool:
    with _CONDITION:
        return _ACTIVE_CHATS > 0


def wait_for_chat_idle(timeout: float = 30.0) -> bool:
    """Wait until no chat turn is active. Returns False if the timeout expires."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    with _CONDITION:
        while _ACTIVE_CHATS > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            _CONDITION.wait(remaining)
        return True
