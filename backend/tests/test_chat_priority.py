from __future__ import annotations

import threading
import time

from backend.inference.chat_priority import chat_priority, chat_priority_active, wait_for_chat_idle


def test_chat_priority_tracks_active_turns_and_releases_waiters():
    assert chat_priority_active() is False
    with chat_priority():
        assert chat_priority_active() is True
        assert wait_for_chat_idle(timeout=0.01) is False
        result: dict[str, bool] = {}

        def waiter() -> None:
            result["idle"] = wait_for_chat_idle(timeout=1.0)

        thread = threading.Thread(target=waiter)
        thread.start()
        time.sleep(0.05)
        assert thread.is_alive()
    thread.join(timeout=1.0)
    assert result.get("idle") is True
    assert chat_priority_active() is False
