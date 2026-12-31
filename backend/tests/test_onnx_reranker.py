from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import BertWordPieceTokenizer, Tokenizer

from backend.hardware import probe as probe_module
from backend.rag import retriever as retriever_module
from backend.rag.onnx_reranker import OnnxCrossEncoder, mostly_non_latin, sigmoid
from backend.rag.prompts import get_domain_preset
from backend.rag.retriever import (
    CrossEncoderReranker,
    default_reranker,
    refusal_threshold_for,
    reranker_status,
)
from backend.rag.retriever import LocalReranker


class _FakeSession:
    """Returns a logit equal to the number of passage tokens in each row."""

    def __init__(self, names=("input_ids", "attention_mask", "token_type_ids")):
        self.names = names
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self):
        return [SimpleNamespace(name=name) for name in self.names]

    def run(self, output_names, feed):
        self.calls.append({key: value.copy() for key, value in feed.items()})
        if "token_type_ids" in feed:
            lengths = [int((row == 1).sum()) for row in feed["token_type_ids"]]
        else:
            lengths = [int(row.sum()) for row in feed["attention_mask"]]
        return [np.array([[float(length)] for length in lengths])]


def _tokenizer() -> Tokenizer:
    tokenizer = BertWordPieceTokenizer(lowercase=True)
    tokenizer.train_from_iterator([f"term{i}" for i in range(60)], vocab_size=120, min_frequency=1)
    return tokenizer


def test_onnx_cross_encoder_pads_each_batch_and_returns_probabilities():
    session = _FakeSession()
    tokenizer = _tokenizer()
    model = OnnxCrossEncoder(session, tokenizer, batch_size=2)
    texts = [
        "term1 term2 term3 term4",
        "term1 term2 term3 term5 term6",
        "term1 term2 term3 term7 term8 term9",
        "term1 term2 term3 term10",
        "term1 term2 term3 term11 term12 term13",
    ]

    scores = model.score("term1 term2", texts)

    passage_tokens = [int((row == 1).sum()) for call in session.calls for row in call["token_type_ids"]]
    assert passage_tokens == [4, 5, 6, 4, 6]
    assert scores == pytest.approx([sigmoid(float(count)) for count in passage_tokens])
    query_tokens = len(tokenizer.encode("term1 term2").ids)
    widths = [
        max(passage_tokens[0:2]) + query_tokens,
        max(passage_tokens[2:4]) + query_tokens,
        passage_tokens[4] + query_tokens,
    ]
    assert [call["input_ids"].shape for call in session.calls] == [(2, widths[0]), (2, widths[1]), (1, widths[2])]
    first = session.calls[0]
    assert first["input_ids"].shape == first["attention_mask"].shape == first["token_type_ids"].shape
    assert first["attention_mask"][0].tolist() == [1] * (4 + query_tokens) + [0] * (widths[0] - 4 - query_tokens)
    assert model.score("anything", []) == []


def test_onnx_cross_encoder_feeds_only_declared_inputs():
    session = _FakeSession(names=("input_ids", "attention_mask"))
    model = OnnxCrossEncoder(session, _tokenizer())

    model.score("term1", ["term2 term3"])

    assert set(session.calls[0]) == {"input_ids", "attention_mask"}


def test_mostly_non_latin_detects_unsupported_scripts():
    assert mostly_non_latin("\u5206\u5305\u5546\u635f\u574f\u623f\u5c4b\u7531\u8c01\u627f\u62c5\u8d39\u7528\uff1f")
    assert mostly_non_latin("\u041a\u0430\u043a\u043e\u0439 \u0441\u0440\u043e\u043a \u0443\u0432\u0435\u0434\u043e\u043c\u043b\u0435\u043d\u0438\u044f \u043e \u0440\u0430\u0441\u0442\u043e\u0440\u0436\u0435\u043d\u0438\u0438 \u0434\u043e\u0433\u043e\u0432\u043e\u0440\u0430?")
    assert not mostly_non_latin("What is the notice period for terminating the agreement?")
    assert not mostly_non_latin("Notice period in \u5408\u540c?")


def _catalog(monkeypatch, tmp_path: Path, *, threshold=0.02, languages=("en",)) -> dict:
    entry = {
        "name": "test-reranker",
        "filename": "reranker.onnx",
        "tokenizer_filename": "reranker-tokenizer.json",
        "refusal_threshold": threshold,
        "max_length": 512,
        "languages": list(languages),
    }
    monkeypatch.setattr(retriever_module, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(retriever_module, "BIN_DIR", tmp_path / "bin")
    from backend.hardware import planner as planner_module

    monkeypatch.setattr(planner_module, "cached_hardware_plan", lambda: {"reranker": entry})
    return entry


def test_reranker_starts_on_fallback_and_loads_a_model_added_later(monkeypatch, tmp_path: Path):
    _catalog(monkeypatch, tmp_path)
    loaded: list[tuple[Path, Path]] = []

    def fake_load(model_path, tokenizer_path, *, max_length, model_name="", **_):
        loaded.append((model_path, tokenizer_path))
        return SimpleNamespace(score=lambda query, texts: [0.5] * len(texts), max_length=max_length, model_name=model_name)

    monkeypatch.setattr(retriever_module, "load_onnx_cross_encoder", fake_load)
    reranker = CrossEncoderReranker()
    assert reranker.backend == "fallback"
    assert reranker.score("notice period", ["a", "b"]) == LocalReranker().score("notice period", ["a", "b"])

    models = tmp_path / "models"
    models.mkdir()
    (models / "reranker.onnx").write_bytes(b"model")
    (models / "reranker-tokenizer.json").write_bytes(b"tokenizer")

    assert reranker.score("notice period", ["a", "b"]) == [0.5, 0.5]
    assert reranker.backend == "onnx"
    assert loaded == [(models / "reranker.onnx", models / "reranker-tokenizer.json")]
    assert reranker.refusal_threshold == 0.02
    assert reranker.languages == ("en",)
    assert reranker.english_only is True


def test_reranker_does_not_retry_a_model_that_failed_to_load(monkeypatch, tmp_path: Path):
    entry = _catalog(monkeypatch, tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    (models / entry["filename"]).write_bytes(b"model")
    (models / entry["tokenizer_filename"]).write_bytes(b"tokenizer")
    attempts: list[Path] = []

    def failing_load(model_path, *_args, **_kwargs):
        attempts.append(model_path)
        raise RuntimeError("corrupt model")

    monkeypatch.setattr(retriever_module, "load_onnx_cross_encoder", failing_load)
    reranker = CrossEncoderReranker()
    assert reranker.ensure_loaded() is False
    assert reranker.ensure_loaded() is False
    assert attempts == [models / "reranker.onnx"]
    assert reranker.backend == "fallback"
    assert "corrupt model" in reranker.last_error
    status = reranker_status(reranker)
    assert status["backend"] == "fallback"
    assert status["degraded"] is True
    assert status["available"] is False
    assert status["warning"]


def test_english_only_model_defers_to_lexical_scorer_for_non_latin_text(monkeypatch, tmp_path: Path):
    _catalog(monkeypatch, tmp_path)
    monkeypatch.setattr(retriever_module, "load_onnx_cross_encoder", lambda *_a, **_k: SimpleNamespace(score=lambda q, t: [0.9] * len(t)))
    models = tmp_path / "models"
    models.mkdir()
    (models / "reranker.onnx").write_bytes(b"model")
    (models / "reranker-tokenizer.json").write_bytes(b"tokenizer")
    reranker = CrossEncoderReranker()
    chinese_query = "\u7ec8\u6b62\u901a\u77e5\u671f"
    chinese_passage = "\u5408\u540c\u53ef\u63d0\u524d\u4e5d\u5341\u5929\u901a\u77e5\u7ec8\u6b62"
    assert reranker.backend == "onnx"
    assert reranker.uses_lexical("notice period", ["Either party may terminate"]) is False
    assert reranker.uses_lexical(chinese_query, ["Either party may terminate"]) is True
    assert reranker.uses_lexical("notice period", [chinese_passage]) is True

    assert reranker.score(chinese_query, ["Either party may terminate"]) == LocalReranker().score(chinese_query, ["Either party may terminate"])


def test_a_model_error_during_scoring_falls_back(monkeypatch, tmp_path: Path):
    _catalog(monkeypatch, tmp_path)
    monkeypatch.setattr(retriever_module, "load_onnx_cross_encoder", lambda *_a, **_k: SimpleNamespace(score=_raise))
    models = tmp_path / "models"
    models.mkdir()
    (models / "reranker.onnx").write_bytes(b"model")
    (models / "reranker-tokenizer.json").write_bytes(b"tokenizer")
    reranker = CrossEncoderReranker()

    scores = reranker.score("indemnity clause", ["Vendor indemnity clause", "Vacation policy"])

    assert reranker.backend == "fallback"
    assert reranker.last_error.startswith("RuntimeError:")
    assert scores[0] > scores[1]


def _raise(query, texts):
    raise RuntimeError("session closed")


@pytest.mark.parametrize(
    ("backend", "threshold", "expected"),
    [
        ("fallback", 0.02, 0.16),
        ("fallback", None, 0.16),
        ("onnx", 0.02, 0.02),
        ("onnx", None, 0.16),
    ],
)
def test_refusal_threshold_follows_the_scorer_that_ranks_the_text(backend, threshold, expected):
    reranker = CrossEncoderReranker(model_path=Path("missing-onnx"))
    reranker.backend = backend
    reranker.refusal_threshold = threshold
    reranker._model = object() if backend == "onnx" else None

    assert refusal_threshold_for(reranker, get_domain_preset("general_business"), "notice period", ["Either party may terminate"]) == pytest.approx(expected)


def test_refusal_threshold_keeps_preset_for_non_latin_text_on_english_only_model():
    reranker = CrossEncoderReranker(model_path=Path("missing-onnx"))
    reranker.backend = "onnx"
    reranker._model = object()
    reranker.refusal_threshold = 0.02
    reranker.languages = ("en",)
    preset = get_domain_preset("general_business")

    assert refusal_threshold_for(reranker, preset, "notice period", ["Either party may terminate"]) == pytest.approx(0.02)
    assert refusal_threshold_for(reranker, preset, "\u901a\u77e5\u671f", ["Either party may terminate"]) == pytest.approx(preset.refusal_threshold)


def test_lexical_reranker_keeps_the_preset_threshold():
    preset = get_domain_preset("legal_compliance")
    assert refusal_threshold_for(LocalReranker(), preset, "notice period", ["text"]) == preset.refusal_threshold
    assert refusal_threshold_for(SimpleNamespace(), None, "notice period", ["text"]) == 0.18


def test_default_reranker_is_shared_between_retrievers():
    assert default_reranker() is default_reranker()
