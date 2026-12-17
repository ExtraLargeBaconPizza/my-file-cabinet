from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from backend.storage.sqlite_store import get_connection


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IngestionJobStore:
    """SQLite-backed queue used to resume pending file work after a restart."""

    def __init__(self, sqlite_path: Path | None = None) -> None:
        self.sqlite_path = sqlite_path

    def _conn(self):
        return get_connection(self.sqlite_path) if self.sqlite_path else get_connection()

    def requeue_stale(self) -> int:
        conn = self._conn()
        try:
            cur = conn.execute(
                "UPDATE ingestion_jobs SET state='queued', stage='queued', updated_at=? "
                "WHERE state NOT IN ('queued', 'error')",
                (_utc_now(),),
            )
            conn.commit()
            return int(cur.rowcount or 0)
        finally:
            conn.close()

    def enqueue_items(self, items: Iterable[tuple[str, str, str]], *, processing: bool = False) -> int:
        now = _utc_now()
        initial_state = "processing" if processing else "queued"
        initial_stage = "extracting" if processing else "queued"
        rows: list[tuple[str, str, str]] = []
        for path, action, folder in items:
            rows.append((str(path), str(action or "upsert"), str(folder or "")))
        if not rows:
            return 0
        conn = self._conn()
        try:
            count = 0
            for path, action, folder in rows:
                conn.execute(
                    """
                    INSERT INTO ingestion_jobs(path, action, folder, state, stage, priority, attempts, created_at, updated_at)
                    VALUES(?, ?, ?, ?, ?, 0, 0, ?, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        action=excluded.action,
                        folder=excluded.folder,
                        state=CASE WHEN ingestion_jobs.state='processing' THEN 'processing' ELSE excluded.state END,
                        stage=CASE WHEN ingestion_jobs.state='processing' THEN ingestion_jobs.stage ELSE excluded.stage END,
                        error=CASE WHEN ingestion_jobs.state='processing' THEN ingestion_jobs.error ELSE NULL END,
                        updated_at=excluded.updated_at
                    """,
                    (path, action, folder, initial_state, initial_stage, now, now),
                )
                count += 1
            conn.commit()
            return count
        finally:
            conn.close()

    def mark_done_items(self, paths: Iterable[str]) -> int:
        items = [str(path) for path in paths if path]
        if not items:
            return 0
        conn = self._conn()
        try:
            deleted = 0
            for start in range(0, len(items), 400):
                chunk = items[start:start + 400]
                placeholders = ",".join("?" for _ in chunk)
                cur = conn.execute(f"DELETE FROM ingestion_jobs WHERE path IN ({placeholders})", chunk)
                deleted += int(cur.rowcount or 0)
            conn.commit()
            return deleted
        finally:
            conn.close()

    def mark_processing(self, path: str, *, stage: str = "extracting") -> None:
        conn = self._conn()
        try:
            conn.execute(
                "UPDATE ingestion_jobs SET state='processing', stage=?, updated_at=? WHERE path=?",
                (stage, _utc_now(), str(path)),
            )
            conn.commit()
        finally:
            conn.close()

    def mark_queued(self, path: str, *, stage: str = "queued") -> None:
        conn = self._conn()
        try:
            conn.execute(
                "UPDATE ingestion_jobs SET state='queued', stage=?, updated_at=? WHERE path=?",
                (stage, _utc_now(), str(path)),
            )
            conn.commit()
        finally:
            conn.close()

    def mark_done(self, path: str) -> None:
        conn = self._conn()
        try:
            conn.execute("DELETE FROM ingestion_jobs WHERE path=?", (str(path),))
            conn.commit()
        finally:
            conn.close()

    def mark_error(self, path: str, error: str | None, *, stage: str = "error") -> None:
        conn = self._conn()
        try:
            conn.execute(
                "UPDATE ingestion_jobs SET state='error', stage=?, attempts=attempts+1, error=?, updated_at=? WHERE path=?",
                (stage, str(error or "ingestion error"), _utc_now(), str(path)),
            )
            conn.commit()
        finally:
            conn.close()

    def queued_jobs(self, folder: str | None = None) -> list[tuple[str, str, str]]:
        conn = self._conn()
        try:
            if folder is None:
                rows = conn.execute(
                    "SELECT path, action, folder FROM ingestion_jobs WHERE state='queued' ORDER BY priority DESC, job_id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT path, action, folder FROM ingestion_jobs WHERE state='queued' AND folder=? ORDER BY priority DESC, job_id ASC",
                    (str(folder),),
                ).fetchall()
            return [(str(r["path"]), str(r["action"] or "upsert"), str(r["folder"] or "")) for r in rows]
        finally:
            conn.close()

    def clear_queued(self, folder: str | None = None) -> int:
        conn = self._conn()
        try:
            if folder is None:
                cur = conn.execute("DELETE FROM ingestion_jobs WHERE state='queued'")
            else:
                cur = conn.execute("DELETE FROM ingestion_jobs WHERE state='queued' AND folder=?", (str(folder),))
            conn.commit()
            return int(cur.rowcount or 0)
        finally:
            conn.close()

    def stats(self) -> dict[str, int]:
        conn = self._conn()
        try:
            rows = conn.execute("SELECT state, COUNT(*) AS n FROM ingestion_jobs GROUP BY state").fetchall()
            return {str(r["state"]): int(r["n"]) for r in rows}
        finally:
            conn.close()
