from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParseBlock:
    text: str
    page_number: int = 0
    section_header: str = ""
    bbox_json: str = "[]"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParseResult:
    blocks: list[ParseBlock] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)  # for tabular/json tabular
    warning: str | None = None
    ocr_confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseParser:
    extensions: tuple[str, ...] = ()

    def can_parse(self, path: str) -> bool:
        return path.lower().endswith(self.extensions)

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        raise NotImplementedError
