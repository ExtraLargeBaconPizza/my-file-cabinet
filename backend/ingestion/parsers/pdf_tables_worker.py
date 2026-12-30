from __future__ import annotations

import json
import os
import re
import sys
from typing import Any


def _max_pages() -> int:
    try:
        return max(1, int(os.environ.get("BRIEFCASE_MAX_TABLE_PAGES", "300")))
    except Exception:
        return 300


def _call_find_tables(page: Any, **kwargs: Any) -> Any:
    try:
        return page.find_tables(**kwargs)
    except TypeError:
        kwargs.pop("use_layout", None)
        try:
            return page.find_tables(**kwargs)
        except TypeError:
            try:
                return page.find_tables()
            except Exception:
                return None
        except Exception:
            return None
    except Exception:
        return None


def _clean_context(text: str) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    return value[:300]


def _context_for_table(blocks: list[Any], top: float) -> str:
    best: tuple[float, str] | None = None
    for block in blocks or []:
        try:
            x0, y0, x1, y1 = float(block[0]), float(block[1]), float(block[2]), float(block[3])
            text = _clean_context(str(block[4] or ""))
        except Exception:
            continue
        if not text or y1 > top + 2.0:
            continue
        gap = top - y1
        if gap > 160.0:
            continue
        if best is None or gap < best[0]:
            best = (gap, text)
    return best[1] if best else ""


def main() -> int:
    if len(sys.argv) < 2:
        return 2
    path = sys.argv[1]
    try:
        try:
            import pymupdf as fitz  # type: ignore
        except Exception:
            import fitz  # type: ignore
        doc = fitz.open(path)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        return 1
    try:
        page_count = int(getattr(doc, "page_count", 0) or 0)
        limit = min(page_count, _max_pages())
        for page_no in range(1, limit + 1):
            try:
                page = doc[page_no - 1]
                page_text = str(page.get_text("text") or "").strip()
                if len(page_text) < 20:
                    continue
                found: list[tuple[list[list[Any]], str, list[float]]] = []
                finder = _call_find_tables(page, use_layout=False)
                tables = list(getattr(finder, "tables", []) or []) if finder is not None else []
                for table_obj in tables[:10]:
                    try:
                        rows = table_obj.extract()
                        bbox = [float(v) for v in getattr(table_obj, "bbox", (0.0, 0.0, 0.0, 0.0))]
                    except Exception:
                        continue
                    if rows:
                        found.append((rows, "pdf_lines", bbox))
                if not found:
                    finder = _call_find_tables(
                        page,
                        vertical_strategy="text",
                        horizontal_strategy="text",
                        use_layout=False,
                    )
                    tables = list(getattr(finder, "tables", []) or []) if finder is not None else []
                    for table_obj in tables[:10]:
                        try:
                            rows = table_obj.extract()
                            bbox = [float(v) for v in getattr(table_obj, "bbox", (0.0, 0.0, 0.0, 0.0))]
                        except Exception:
                            continue
                        if rows:
                            found.append((rows, "pdf_text", bbox))
                if not found:
                    continue
                blocks = []
                try:
                    blocks = list(page.get_text("blocks") or [])
                except Exception:
                    blocks = []
                for idx, (rows, method, bbox) in enumerate(found, start=1):
                    context = _context_for_table(blocks, bbox[1] if len(bbox) >= 2 else 0.0)
                    payload = {
                        "page": page_no,
                        "index": idx,
                        "rows": rows,
                        "bbox": bbox,
                        "context_text": context,
                        "extraction_method": method,
                    }
                    print(json.dumps(payload, ensure_ascii=False, default=str), flush=True)
            except Exception as exc:
                print(json.dumps({"page": page_no, "error": str(exc)}), flush=True)
                continue
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
