from __future__ import annotations

import asyncio
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from backend.config import MODELS_DIR


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def missing_ocr_packages() -> list[str]:
    """Return Python packages required so OCR works without a manual setup step.

    Tesseract is used when a working system binary plus pytesseract are already
    present; otherwise the bundled RapidOCR ONNX runtime is installed so OCR is
    available out of the box.
    """
    missing: list[str] = []
    if not _has_module("fitz"):
        missing.append("pymupdf")
    if not _has_module("rapidocr_onnxruntime"):
        engine = None
        if _has_module("pytesseract"):
            try:
                from backend.ingestion.ocr import detect_ocr_backend, reset_ocr_cache

                reset_ocr_cache()
                engine = detect_ocr_backend()
            except Exception:
                engine = None
        if engine != "tesseract":
            missing.append("rapidocr-onnxruntime")
    return missing


async def ensure_ocr_runtime() -> dict[str, Any]:
    raw_skip = os.environ.get("BRIEFCASE_SKIP_PIP_SETUP", "")
    if raw_skip.strip().lower() in {"1", "true", "yes", "on"}:
        return {"ok": True, "packages": [], "skipped": True, "error": None}
    missing = await asyncio.to_thread(missing_ocr_packages)
    if not missing:
        return {"ok": True, "packages": [], "error": None}
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            *missing,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            output_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=900)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            return {"ok": False, "packages": missing, "error": "OCR package install timed out"}
        output = (output_bytes or b"").decode("utf-8", errors="ignore").strip()
        importlib.invalidate_caches()
        try:
            from backend.ingestion.ocr import reset_ocr_cache

            reset_ocr_cache()
        except Exception:
            pass
        ok = proc.returncode == 0
        return {
            "ok": ok,
            "packages": missing,
            "output": output[-2000:],
            "error": None if ok else (output[-1000:] or f"pip exited with code {proc.returncode}"),
        }
    except Exception as e:
        return {"ok": False, "packages": missing, "error": str(e)}


def _unique_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in items:
        filename = Path(str(item.get("filename") or "")).name
        if not filename or filename in seen:
            continue
        seen.add(filename)
        deduped.append({**item, "filename": filename})
    return deduped


def build_setup_items(selection: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build the required one-time setup download list for the planned hardware."""
    if selection is None:
        from backend.hardware.planner import cached_hardware_plan

        selection = cached_hardware_plan()
    selection = selection or {}
    items: list[dict[str, Any]] = []

    llm = selection.get("llm") or {}
    if isinstance(llm, dict) and llm.get("filename"):
        files = [item for item in (llm.get("files") or []) if isinstance(item, dict) and item.get("filename")]
        if not files:
            files = [{
                "filename": str(llm["filename"]),
                "source_filename": llm.get("source_filename"),
                "size_bytes": int(llm.get("size_bytes") or 0),
            }]
        model_id = str(llm.get("name") or Path(str(llm["filename"])).stem)
        single = len(files) == 1
        for file_entry in files:
            items.append({
                "filename": str(file_entry.get("filename")),
                "source_filename": file_entry.get("source_filename"),
                "repo_id": llm.get("repo_id"),
                "total_bytes": int(file_entry.get("size_bytes") or 0),
                "expected_sha256": llm.get("sha256"),
                "model_id": model_id,
                "role": "llm",
                "register_active": single,
            })

    embedding = selection.get("embedding") or {}
    embedding_backend = str(selection.get("embedding_backend") or "llama").strip().lower()
    if embedding_backend == "llama" and isinstance(embedding, dict) and embedding.get("filename"):
        items.append({
            "filename": str(embedding["filename"]),
            "repo_id": embedding.get("repo_id"),
            "total_bytes": int(embedding.get("size_bytes") or 0),
            "expected_sha256": embedding.get("sha256"),
            "model_id": str(embedding.get("name") or Path(str(embedding["filename"])).stem),
            "role": "embedding",
        })

    vlm = selection.get("vlm") or {}
    if isinstance(vlm, dict) and vlm.get("filename"):
        vlm_name = str(vlm.get("name") or Path(str(vlm["filename"])).stem)
        items.append({
            "filename": str(vlm["filename"]),
            "repo_id": vlm.get("repo_id"),
            "total_bytes": int(vlm.get("size_bytes") or 0),
            "expected_sha256": vlm.get("sha256"),
            "model_id": vlm_name,
            "role": "vlm",
        })
        if vlm.get("mmproj"):
            items.append({
                "filename": str(vlm["mmproj"]),
                "repo_id": vlm.get("repo_id"),
                "total_bytes": 0,
                "model_id": f"{vlm_name} projector",
                "role": "vlm_mmproj",
            })

    reranker = selection.get("reranker") or {}
    if isinstance(reranker, dict) and reranker.get("filename"):
        reranker_name = str(reranker.get("name") or Path(str(reranker["filename"])).stem)
        items.append({
            "filename": str(reranker["filename"]),
            "source_filename": reranker.get("source_filename"),
            "repo_id": reranker.get("repo_id"),
            "total_bytes": int(reranker.get("size_bytes") or 0),
            "expected_sha256": reranker.get("sha256"),
            "model_id": reranker_name,
            "role": "reranker",
            "optional": True,
        })
        if reranker.get("tokenizer_filename"):
            items.append({
                "filename": str(reranker["tokenizer_filename"]),
                "source_filename": reranker.get("tokenizer_source_filename") or "tokenizer.json",
                "repo_id": reranker.get("repo_id"),
                "total_bytes": int(reranker.get("tokenizer_size_bytes") or 0),
                "model_id": f"{reranker_name} tokenizer",
                "role": "reranker_tokenizer",
                "optional": True,
            })

    return _unique_items(items)


def setup_missing_items(
    items: list[dict[str, Any]] | None = None,
    *,
    models_dir: Path | None = None,
    include_optional: bool = True,
) -> list[dict[str, Any]]:
    resolved_items = build_setup_items() if items is None else items
    root = Path(models_dir or MODELS_DIR)
    missing: list[dict[str, Any]] = []
    for item in resolved_items:
        if not include_optional and item.get("optional"):
            continue
        destination = root / Path(str(item.get("filename") or "")).name
        try:
            size = destination.stat().st_size if destination.exists() and destination.is_file() else 0
        except Exception:
            size = 0
        if size <= 0:
            missing.append(item)
    return missing
