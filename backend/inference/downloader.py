from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import quote

import httpx

from backend.config import MODELS_DIR


def compute_progress_snapshot(
    *,
    downloaded_bytes: int,
    total_bytes: int,
    elapsed_seconds: float,
    status: str,
) -> dict[str, Any]:
    downloaded = max(0, int(downloaded_bytes))
    total = max(0, int(total_bytes))
    elapsed = max(0.0, float(elapsed_seconds))
    speed_bps = (downloaded / elapsed) if elapsed > 0 else 0.0
    remaining = max(0, total - downloaded)
    eta = int(remaining / speed_bps) if speed_bps > 0 else 0
    percent = round((downloaded / total) * 100.0, 2) if total > 0 else 0.0
    return {
        "downloaded_bytes": downloaded,
        "total_bytes": total,
        "speed_mbps": round(speed_bps / (1024 ** 2), 2),
        "eta_seconds": eta,
        "percent": min(100.0, max(0.0, percent)),
        "status": status,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ModelDownloader:
    def __init__(self, *, models_dir: Path | None = None, base_url: str | None = None) -> None:
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.base_url = (base_url or os.environ.get("BRIEFCASE_MODEL_DOWNLOAD_BASE", "https://huggingface.co")).rstrip("/")
        self._lock = threading.RLock()
        self._task: asyncio.Task | None = None
        self.on_ready: Any = None
        self._state: dict[str, Any] = {
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "speed_mbps": 0.0,
            "eta_seconds": 0,
            "percent": 0.0,
            "status": "idle",
            "model_id": None,
            "filename": None,
            "destination": None,
            "sha256": None,
            "expected_sha256": None,
            "verified": False,
            "error": None,
            "setup": False,
            "stage": None,
            "files": [],
            "warnings": [],
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["files"] = [dict(item) for item in (self._state.get("files") or [])]
            return snap

    def _update(self, **updates: Any) -> dict[str, Any]:
        with self._lock:
            self._state.update(updates)
            snap = dict(self._state)
            snap["files"] = [dict(item) for item in (self._state.get("files") or [])]
            return snap

    def mark_ready(self, *, path: Path, size_bytes: int, sha256: str, model_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._state.get("setup"):
                # A multi-model setup batch owns the progress snapshot; registering
                # the active LLM must not clobber it back to single-file state.
                snap = dict(self._state)
                snap["files"] = [dict(item) for item in (self._state.get("files") or [])]
                return snap
        return self._update(
            downloaded_bytes=int(size_bytes),
            total_bytes=int(size_bytes),
            speed_mbps=0.0,
            eta_seconds=0,
            percent=100.0,
            status="ready",
            model_id=model_id or Path(path).name,
            filename=Path(path).name,
            destination=str(path),
            sha256=sha256,
            verified=True,
            error=None,
            setup=False,
            stage=None,
            files=[],
        )

    def _build_url(self, *, filename: str, repo_id: str | None, url: str | None, source_filename: str | None = None) -> str:
        if url:
            return url
        if not repo_id:
            raise ValueError("A model download URL or repository id is required")
        remote_name = Path(str(source_filename or filename)).as_posix()
        return f"{self.base_url}/{repo_id}/resolve/main/{quote(remote_name)}"

    async def _download_one(
        self,
        *,
        filename: str,
        repo_id: str | None = None,
        url: str | None = None,
        total_bytes: int = 0,
        expected_sha256: str | None = None,
        progress_cb: Any = None,
        source_filename: str | None = None,
    ) -> dict[str, Any]:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        destination = self.models_dir / filename
        partial = destination.with_name(destination.name + ".part")
        target_url = self._build_url(filename=filename, repo_id=repo_id, url=url, source_filename=source_filename)
        if progress_cb is not None:
            progress_cb(0, int(total_bytes or 0), "downloading")
        resume_offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={resume_offset}-"} if resume_offset > 0 else {}
        async with httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(60.0, connect=30.0)) as client:
            async with client.stream("GET", target_url, headers=headers) as response:
                if response.status_code == 416 and resume_offset > 0:
                    total = int(total_bytes or resume_offset)
                    if partial.exists():
                        os.replace(partial, destination)
                    if progress_cb is not None:
                        progress_cb(resume_offset, total, "verifying")
                else:
                    response.raise_for_status()
                    resumed = resume_offset > 0 and response.status_code == 206
                    if not resumed:
                        resume_offset = 0
                    content_length = int(response.headers.get("content-length") or 0)
                    content_range = response.headers.get("content-range") or ""
                    range_total = 0
                    if "/" in content_range:
                        try:
                            range_total = int(content_range.rsplit("/", 1)[-1])
                        except ValueError:
                            range_total = 0
                    total = range_total or (resume_offset + content_length if resumed else content_length) or int(total_bytes or 0)
                    downloaded = resume_offset
                    if progress_cb is not None:
                        progress_cb(downloaded, total, "downloading")
                    mode = "ab" if resumed else "wb"
                    with partial.open(mode) as f:
                        async for chunk in response.aiter_bytes(chunk_size=1024 * 256):
                            if not chunk:
                                continue
                            f.write(chunk)
                            downloaded += len(chunk)
                            if progress_cb is not None:
                                progress_cb(downloaded, total, "downloading")
                    if not partial.exists():
                        raise RuntimeError("Download produced no local file")
                    os.replace(partial, destination)
                    if progress_cb is not None:
                        progress_cb(downloaded, total or downloaded, "verifying")
        digest = await asyncio.to_thread(_sha256_file, destination)
        if expected_sha256 and digest.lower() != expected_sha256.lower():
            raise ValueError("SHA-256 verification failed")
        size = destination.stat().st_size
        return {
            "path": destination,
            "size": size,
            "sha256": digest,
            "expected_sha256": expected_sha256,
            "total_bytes": int(total_bytes or 0),
        }

    async def start(
        self,
        *,
        filename: str,
        repo_id: str | None = None,
        url: str | None = None,
        total_bytes: int = 0,
        expected_sha256: str | None = None,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        safe_name = Path(filename).name
        if not safe_name:
            raise ValueError("A model filename is required")
        destination = self.models_dir / safe_name
        if destination.exists() and destination.is_file():
            existing_size = destination.stat().st_size
            if existing_size > 0:
                snapshot = self.mark_ready(
                    path=destination,
                    size_bytes=existing_size,
                    sha256=expected_sha256 or "",
                    model_id=model_id or safe_name.removesuffix(".gguf").lower(),
                )
                if self.on_ready is not None:
                    try:
                        self.on_ready(path=destination, size_bytes=existing_size, sha256=expected_sha256, model_id=snapshot.get("model_id"))
                    except Exception:
                        pass
                return snapshot
        with self._lock:
            active = self._task is not None and not self._task.done()
            same_file = self._state.get("filename") == safe_name and self._state.get("status") in {"downloading", "verifying", "ready"}
            if active and same_file:
                return self.snapshot()
            if not active and same_file and self._state.get("status") == "ready":
                destination_prev = self._state.get("destination")
                if destination_prev and Path(destination_prev).exists():
                    return self.snapshot()
            resolved_model_id = model_id or safe_name.removesuffix(".gguf").lower()
            self._state = {
                **self._state,
                "downloaded_bytes": 0,
                "total_bytes": int(total_bytes or 0),
                "speed_mbps": 0.0,
                "eta_seconds": 0,
                "percent": 0.0,
                "status": "downloading",
                "model_id": resolved_model_id,
                "filename": safe_name,
                "destination": str(self.models_dir / safe_name),
                "sha256": None,
                "expected_sha256": expected_sha256,
                "verified": False,
                "error": None,
            "setup": False,
            "stage": None,
            "files": [],
            "warnings": [],
        }
            self._task = asyncio.create_task(
                self._run_single(
                    filename=safe_name,
                    repo_id=repo_id,
                    url=url,
                    total_bytes=int(total_bytes or 0),
                    expected_sha256=expected_sha256,
                    model_id=resolved_model_id,
                )
            )
            return self.snapshot()

    async def _run_single(
        self,
        *,
        filename: str,
        repo_id: str | None,
        url: str | None,
        total_bytes: int,
        expected_sha256: str | None,
        model_id: str,
    ) -> None:
        started = time.monotonic()

        def progress_cb(downloaded: int, total: int, phase: str) -> None:
            elapsed = max(0.001, time.monotonic() - started)
            speed_bps = downloaded / elapsed
            known_total = int(total or downloaded or 0)
            remaining = max(0, known_total - int(downloaded))
            self._update(
                downloaded_bytes=int(downloaded),
                total_bytes=known_total,
                speed_mbps=round(speed_bps / (1024 ** 2), 2) if speed_bps > 0 else 0.0,
                eta_seconds=int(remaining / speed_bps) if speed_bps > 0 else 0,
                percent=round((downloaded / known_total) * 100.0, 2) if known_total else 0.0,
                status=phase,
            )

        try:
            result = await self._download_one(
                filename=filename,
                repo_id=repo_id,
                url=url,
                total_bytes=total_bytes,
                expected_sha256=expected_sha256,
                progress_cb=progress_cb,
            )
            path = result["path"]
            size = int(result["size"])
            self._update(
                downloaded_bytes=size,
                total_bytes=size,
                speed_mbps=0.0,
                eta_seconds=0,
                percent=100.0,
                status="ready",
                sha256=result.get("sha256"),
                verified=True,
                error=None,
            )
            if self.on_ready is not None:
                try:
                    self.on_ready(path=path, size_bytes=size, sha256=result.get("sha256"), model_id=model_id)
                except Exception:
                    pass
        except asyncio.CancelledError:
            self._update(status="idle", speed_mbps=0.0, eta_seconds=0)
            raise
        except Exception as e:
            self._update(status="error", speed_mbps=0.0, eta_seconds=0, error=str(e))

    async def start_setup(self, *, items: list[dict[str, Any]], pre_install: Any = None) -> dict[str, Any]:
        prepared: list[dict[str, Any]] = []
        for raw in items:
            filename = Path(str(raw.get("filename") or "")).name
            if not filename:
                continue
            total = int(raw.get("total_bytes") or 0)
            prepared.append({
                "filename": filename,
                "source_filename": str(raw.get("source_filename") or "") or None,
                "repo_id": raw.get("repo_id"),
                "url": raw.get("url"),
                "total_bytes": total,
                "size_bytes": total,
                "expected_sha256": raw.get("expected_sha256"),
                "model_id": raw.get("model_id") or filename.removesuffix(".gguf").lower(),
                "role": raw.get("role") or "model",
                "optional": bool(raw.get("optional")),
                "register_active": raw.get("register_active", True),
                "downloaded_bytes": 0,
                "percent": 0.0,
                "status": "pending",
                "error": None,
                "destination": str(self.models_dir / filename),
                "sha256": None,
            })
        if not prepared:
            raise ValueError("No setup models are configured for this device")
        with self._lock:
            active = self._task is not None and not self._task.done()
            if active:
                return self.snapshot()
            self._state = {
                "downloaded_bytes": 0,
                "total_bytes": sum(int(item["total_bytes"] or 0) for item in prepared),
                "speed_mbps": 0.0,
                "eta_seconds": 0,
                "percent": 0.0,
                "status": "downloading",
                "model_id": None,
                "filename": None,
                "destination": None,
                "sha256": None,
                "expected_sha256": None,
                "verified": False,
                "error": None,
                "setup": True,
                "stage": "preparing",
                "files": prepared,
                "warnings": [],
            }
            self._task = asyncio.create_task(self._run_setup(prepared, pre_install))
            return self.snapshot()

    def _sync_batch(
        self,
        files: list[dict[str, Any]],
        *,
        status: str,
        stage: str | None,
        filename: str | None,
        model_id: str | None,
        destination: str | None,
        speed_mbps: float = 0.0,
        eta_seconds: int = 0,
    ) -> None:
        downloaded = sum(int(item.get("downloaded_bytes") or 0) for item in files)
        total = sum(max(int(item.get("total_bytes") or 0), int(item.get("downloaded_bytes") or 0)) for item in files)
        percent = min(100.0, max(0.0, round((downloaded / total) * 100.0, 2))) if total > 0 else 0.0
        self._update(
            files=[dict(item) for item in files],
            downloaded_bytes=downloaded,
            total_bytes=total,
            percent=percent,
            speed_mbps=round(max(0.0, float(speed_mbps)), 2),
            eta_seconds=max(0, int(eta_seconds)),
            status=status,
            stage=stage,
            filename=filename,
            model_id=model_id,
            destination=destination,
        )

    def _notify_llm_ready(self, item: dict[str, Any], path: Path, size: int, sha256: str) -> None:
        if item.get("role") != "llm" or item.get("register_active") is False or self.on_ready is None:
            return
        try:
            self.on_ready(path=path, size_bytes=size, sha256=sha256, model_id=item.get("model_id"))
        except Exception:
            pass

    async def _run_setup(self, files: list[dict[str, Any]], pre_install: Any = None) -> None:
        errors: list[str] = []
        warnings: list[str] = []
        try:
            if pre_install is not None:
                self._sync_batch(
                    files,
                    status="downloading",
                    stage="installing_ocr",
                    filename=None,
                    model_id="ocr",
                    destination=None,
                )
                try:
                    pre_result = pre_install()
                    if asyncio.iscoroutine(pre_result):
                        pre_result = await pre_result
                    if isinstance(pre_result, dict) and not pre_result.get("ok", True):
                        errors.append(str(pre_result.get("error") or "OCR setup failed"))
                except Exception as e:
                    errors.append(f"OCR setup failed: {e}")

            for index, item in enumerate(files):
                filename = str(item["filename"])
                destination = self.models_dir / filename
                profile = str(item.get("role") or "model")
                model_id = str(item.get("model_id") or filename)
                total = int(item.get("total_bytes") or 0)
                existing_size = 0
                if destination.exists() and destination.is_file():
                    try:
                        existing_size = destination.stat().st_size
                    except Exception:
                        existing_size = 0
                if existing_size > 0:
                    item.update({
                        "status": "ready",
                        "downloaded_bytes": existing_size,
                        "total_bytes": existing_size,
                        "size_bytes": existing_size,
                        "percent": 100.0,
                        "error": None,
                        "destination": str(destination),
                        "sha256": item.get("expected_sha256") or None,
                    })
                    self._sync_batch(
                        files,
                        status="downloading" if index < len(files) - 1 else "verifying",
                        stage=f"ready:{profile}",
                        filename=filename,
                        model_id=model_id,
                        destination=str(destination),
                    )
                    self._notify_llm_ready(item, destination, existing_size, str(item.get("expected_sha256") or ""))
                    continue

                item.update({
                    "status": "downloading",
                    "downloaded_bytes": 0,
                    "percent": 0.0,
                    "error": None,
                    "destination": str(destination),
                })
                item_started = time.monotonic()

                def progress_cb(downloaded: int, item_total: int, phase: str, *, _item: dict[str, Any] = item) -> None:
                    if item_total:
                        _item["total_bytes"] = int(item_total)
                        _item["size_bytes"] = int(item_total)
                    _item["downloaded_bytes"] = int(downloaded)
                    _item["status"] = phase
                    known_total = int(_item.get("total_bytes") or 0)
                    _item["percent"] = min(100.0, max(0.0, round((downloaded / known_total) * 100.0, 2))) if known_total else 0.0
                    elapsed = max(0.001, time.monotonic() - item_started)
                    speed_bps = downloaded / elapsed
                    remaining = max(0, known_total - int(downloaded))
                    self._sync_batch(
                        files,
                        status=("verifying" if phase == "verifying" else "downloading"),
                        stage=f"{phase}:{profile}",
                        filename=filename,
                        model_id=model_id,
                        destination=str(destination),
                        speed_mbps=round(speed_bps / (1024 ** 2), 2) if speed_bps > 0 else 0.0,
                        eta_seconds=int(remaining / speed_bps) if speed_bps > 0 else 0,
                    )

                try:
                    result = await self._download_one(
                        filename=filename,
                        repo_id=item.get("repo_id"),
                        url=item.get("url"),
                        total_bytes=total,
                        expected_sha256=item.get("expected_sha256"),
                        progress_cb=progress_cb,
                        source_filename=item.get("source_filename"),
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    optional = bool(item.get("optional"))
                    item.update({"status": "skipped" if optional else "error", "error": str(e), "percent": 0.0})
                    if optional:
                        warnings.append(f"{model_id}: {e}")
                        self._sync_batch(
                            files,
                            status="downloading" if index < len(files) - 1 else "verifying",
                            stage=f"skipped:{profile}",
                            filename=filename,
                            model_id=model_id,
                            destination=None,
                        )
                        continue
                    errors.append(f"{model_id}: {e}")
                    self._sync_batch(
                        files,
                        status="error",
                        stage=f"error:{profile}",
                        filename=filename,
                        model_id=model_id,
                        destination=str(destination),
                    )
                    continue

                path = result["path"]
                size = int(result["size"])
                sha = str(result.get("sha256") or "")
                item.update({
                    "status": "ready",
                    "downloaded_bytes": size,
                    "total_bytes": size,
                    "size_bytes": size,
                    "percent": 100.0,
                    "sha256": sha or None,
                    "error": None,
                    "destination": str(path),
                })
                self._sync_batch(
                    files,
                    status="downloading" if index < len(files) - 1 else "verifying",
                    stage=f"ready:{profile}",
                    filename=filename,
                    model_id=model_id,
                    destination=str(path),
                )
                self._notify_llm_ready(item, path, size, sha)

            if errors:
                self._sync_batch(
                    files,
                    status="error",
                    stage="error",
                    filename=None,
                    model_id=None,
                    destination=None,
                )
                self._update(error="; ".join(errors), verified=False, warnings=list(warnings))
            else:
                downloaded = sum(int(item.get("downloaded_bytes") or 0) for item in files)
                total = sum(max(int(item.get("total_bytes") or 0), int(item.get("downloaded_bytes") or 0)) for item in files)
                self._update(
                    files=[dict(item) for item in files],
                    downloaded_bytes=downloaded,
                    total_bytes=total,
                    speed_mbps=0.0,
                    eta_seconds=0,
                    percent=100.0,
                    status="ready",
                    stage=None,
                    error=None,
                    verified=True,
                    setup=True,
                    filename=None,
                    model_id=None,
                    destination=None,
                    warnings=list(warnings),
                )
        except asyncio.CancelledError:
            self._update(status="idle", speed_mbps=0.0, eta_seconds=0, stage=None)
            raise
        except Exception as e:
            self._update(status="error", speed_mbps=0.0, eta_seconds=0, error=str(e), stage="error")

    async def events(self, interval: float = 0.5) -> AsyncIterator[dict[str, Any]]:
        while True:
            yield self.snapshot()
            await asyncio.sleep(interval)
