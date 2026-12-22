from __future__ import annotations

import json
import sys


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
        for page_no, page in enumerate(doc, start=1):
            try:
                finder = page.find_tables()
                tables = list(getattr(finder, "tables", []) or [])
            except Exception as exc:
                print(json.dumps({"page": page_no, "error": str(exc)}), flush=True)
                continue
            for idx, table_obj in enumerate(tables, start=1):
                try:
                    rows = table_obj.extract()
                except Exception:
                    continue
                if rows:
                    print(json.dumps({"page": page_no, "index": idx, "rows": rows}, ensure_ascii=False), flush=True)
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
