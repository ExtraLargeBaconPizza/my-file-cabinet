from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

_NON_LATIN_RE = re.compile(
    "["
    "\u0370-\u03ff"
    "\u0400-\u04ff"
    "\u0590-\u05ff"
    "\u0600-\u06ff"
    "\u0900-\u097f"
    "\u0e00-\u0e7f"
    "\u3040-\u30ff"
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\uac00-\ud7af"
    "]"
)

_NON_LATIN_SHARE = 0.2


def sigmoid(value: float) -> float:
    value = float(value)
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def mostly_non_latin(text: str) -> bool:
    """Return True when enough of a text's letters are in a script other than Latin.

    Covers Greek, Cyrillic, Hebrew, Arabic, Devanagari, Thai, Japanese, Chinese
    and Korean. An English-only cross-encoder scores these unreliably.
    """
    letters = [ch for ch in str(text or "") if ch.isalpha()]
    if len(letters) < 3:
        return False
    non_latin = sum(1 for ch in letters if _NON_LATIN_RE.match(ch))
    return non_latin / len(letters) > _NON_LATIN_SHARE


def any_mostly_non_latin(query: str, texts: list[str]) -> bool:
    if mostly_non_latin(query):
        return True
    return any(mostly_non_latin(text) for text in texts)


class OnnxCrossEncoder:
    """Score (query, passage) pairs with an ONNX cross-encoder on the CPU."""

    backend = "onnx"

    def __init__(
        self,
        session: Any,
        tokenizer: Any,
        *,
        max_length: int = 512,
        batch_size: int = 16,
        model_name: str = "",
    ):
        self._session = session
        self._tokenizer = tokenizer
        self._input_names = {item.name for item in session.get_inputs()}
        self._max_length = max(32, int(max_length or 512))
        self._batch_size = max(1, int(batch_size or 16))
        self.model_name = model_name
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=self._max_length, strategy="longest_first")

    def _feed(self, query: str, texts: list[str]) -> dict[str, Any]:
        import numpy as np

        encodings = self._tokenizer.encode_batch([(query, text) for text in texts], add_special_tokens=True)
        longest = max(len(item.ids) for item in encodings)
        shape = (len(encodings), longest)
        input_ids = np.zeros(shape, dtype=np.int64)
        attention_mask = np.zeros(shape, dtype=np.int64)
        token_type_ids = np.zeros(shape, dtype=np.int64)
        for index, item in enumerate(encodings):
            input_ids[index, : len(item.ids)] = item.ids
            attention_mask[index, : len(item.attention_mask)] = item.attention_mask
            token_type_ids[index, : len(item.type_ids)] = item.type_ids
        feed: dict[str, Any] = {}
        if "input_ids" in self._input_names:
            feed["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = token_type_ids
        return feed

    def _score_batch(self, query: str, texts: list[str]) -> list[float]:
        import numpy as np

        output = self._session.run(None, self._feed(query, texts))[0]
        return [sigmoid(float(np.ravel(row)[0])) for row in output]

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores: list[float] = []
        for start in range(0, len(texts), self._batch_size):
            scores.extend(self._score_batch(query, texts[start : start + self._batch_size]))
        return scores


def load_onnx_cross_encoder(
    model_path: Path,
    tokenizer_path: Path,
    *,
    max_length: int = 512,
    batch_size: int = 16,
    model_name: str = "",
) -> OnnxCrossEncoder:
    """Build an ONNX session and tokenizer for a reranker model.

    The imports stay inside this function so a missing optional package only
    affects reranking; the caller falls back to the built-in scorer.
    """
    import onnxruntime as ort
    from tokenizers import Tokenizer

    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return OnnxCrossEncoder(
        session,
        tokenizer,
        max_length=max_length,
        batch_size=batch_size,
        model_name=model_name or model_path.stem,
    )
