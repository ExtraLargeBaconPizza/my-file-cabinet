from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace


def _load_benchmark_module():
    path = Path(__file__).resolve().parents[2] / "data" / "eval" / "run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark_test_mod", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _record(**overrides):
    base = {
        "gold_correct": False,
        "effective_correct": False,
        "hallucination": False,
        "effective_hallucination": False,
        "judge_correct": None,
        "expected_intent": "DIRECT_LOOKUP",
        "intent_correct": True,
        "negative_case": False,
        "refused": False,
        "error": None,
        "source_recall": None,
        "source_hit": False,
        "retrieval_present": False,
        "retrieval_source_recall": None,
        "retrieval_source_hit": None,
        "source_hit_answered": None,
        "citation_precision": None,
        "citation_precision_answered_zero": None,
        "citation_count": 0,
        "ttft_seconds": 1.0,
        "total_response_time_seconds": 2.0,
        "route_latency_seconds": 0.1,
        "tokens_per_second_est": 10.0,
        "verification": {},
        "verifier_escalated": False,
        "verifier_stage": "",
        "verification_added_seconds": None,
        "confidence": {},
        "confidence_level": "",
        "route": {"intent": "DIRECT_LOOKUP"},
        "cancelled": False,
    }
    base.update(overrides)
    return base


def test_group_summary_reports_answer_accuracy_alongside_gold_accuracy():
    mod = _load_benchmark_module()
    records = [
        _record(gold_correct=True, effective_correct=True),
        _record(gold_correct=False, hallucination=True, effective_hallucination=True),
        _record(gold_correct=True, effective_correct=True, negative_case=True),
    ]
    summary = mod._group_summary(records)
    assert summary["gold_answer_accuracy_pct"] == 66.67
    assert summary["answer_accuracy_pct"] == 50.0
    assert summary["answerable_cases"] == 2
    assert summary["answerable_correct_cases"] == 1
    assert summary["negative_accuracy_pct"] == 100.0


def test_refusal_detection_accepts_could_not_be_determined():
    mod = _load_benchmark_module()
    assert mod.is_refusal("The percentage distribution could not be determined from the provided evidence.")


def test_refusal_detection_accepts_plural_denials():
    mod = _load_benchmark_module()
    assert mod.is_refusal(
        "The provided documents do not contain information regarding when the Frankish identity emerged."
    )
    assert mod.is_refusal("The sources do not mention that policy.")
    assert mod.is_refusal("Records did not provide information about the requested detail.")


def test_build_fresh_eval_stores_ingests_only_selected_domains(tmp_path: Path):
    from backend.storage.duckdb_store import open_duckdb

    mod = _load_benchmark_module()
    eval_root = tmp_path / "eval"
    docs = eval_root / "mini" / "docs" / "data"
    docs.mkdir(parents=True)
    (docs / "items.csv").write_text("Id,Name\n1,Alpha\n2,Beta\n", encoding="utf-8")
    other = eval_root / "other" / "docs" / "data"
    other.mkdir(parents=True)
    (other / "other.csv").write_text("Id,Name\n1,Other\n", encoding="utf-8")

    cases = [{"domain": "mini", "question": "How many items?", "source_docs": ["docs/data/items.csv"]}]
    temp_dir = tmp_path / "sandbox"
    temp_dir.mkdir()
    sqlite_path, duckdb_path, lancedb_dir = mod._build_fresh_eval_stores(cases, eval_root, temp_dir)
    assert sqlite_path.exists() and duckdb_path.exists() and lancedb_dir.exists()
    with open_duckdb(duckdb_path) as conn:
        rows = conn.execute("SELECT file_path, dataset_id, table_name FROM tabular_files").fetchall()
    assert len(rows) == 1
    assert Path(rows[0][0]).name == "items.csv"
    assert rows[0][1].startswith("ds:")
    assert rows[0][2].startswith("tbl_")


def test_refusal_detection_does_not_flag_substantive_cited_answers():
    mod = _load_benchmark_module()
    substantive = (
        "The defence is not available in Wales, whereas it remains available in England, "
        "which creates divergence for cross-border cases [[cite:1:0:abc]]."
    )
    assert mod.is_refusal(substantive) is False
    long_answer = (
        "Barry Hughes discussed the implications of the Bill at length, explaining several "
        "differences between England and Wales, including how guidance would need to be "
        "updated for staff working across the border. " * 4
    )
    assert mod.is_refusal(long_answer) is False
    assert mod.is_refusal("The information is not available.") is True


def test_group_summary_reports_unjudged_semantic_cases():
    mod = _load_benchmark_module()
    records = [
        _record(semantic_mode=True, det_correct=False, semantic_unjudged=True),
        _record(semantic_mode=True, det_correct=False, semantic_unjudged=False, judge_correct=False),
        _record(semantic_mode=False),
    ]
    summary = mod._group_summary(records)
    assert summary["semantic_cases"] == 2
    assert summary["semantic_unjudged_cases"] == 1
    assert summary["llm_judge_cases"] == 1


def test_group_summary_tracks_intent_accuracy_by_route_source():
    mod = _load_benchmark_module()
    records = [
        _record(intent_correct=True, route={"intent": "DIRECT_LOOKUP", "route_source": "heuristic"}),
        _record(intent_correct=False, route={"intent": "TABULAR_ANALYTICS", "route_source": "llm"}),
        _record(intent_correct=True, route={"intent": "DIRECT_LOOKUP", "route_source": "llm"}),
    ]
    summary = mod._group_summary(records)
    assert summary["intent_accuracy_by_route_source"]["heuristic"] == {"cases": 1, "accuracy_pct": 100.0}
    assert summary["intent_accuracy_by_route_source"]["llm"] == {"cases": 2, "accuracy_pct": 50.0}


def test_benchmark_parser_enables_llm_judge_by_default_with_opt_out():
    mod = _load_benchmark_module()
    parser = mod.build_parser()
    assert parser.parse_args([]).llm_judge is True
    assert parser.parse_args(["--no-llm-judge"]).llm_judge is False
    assert parser.parse_args(["--llm-judge"]).llm_judge is True
    assert parser.parse_args([]).n_ctx is None
    assert parser.parse_args(["--n-ctx", "16384"]).n_ctx == 16384


def test_judge_prompt_is_budgeted_to_the_running_context(tmp_path: Path):
    mod = _load_benchmark_module()
    docs = tmp_path / "eval" / "general_business" / "docs"
    docs.mkdir(parents=True)
    (docs / "long.txt").write_text(
        "Barry Hughes evidence session transcript. " * 4000,
        encoding="utf-8",
    )
    case = {
        "id": "general_business-test",
        "domain": "general_business",
        "question": "Summarize Barry Hughes's discussion.",
        "expected_answer": "Barry Hughes discussed the evidence session.",
        "source_docs": ["docs/long.txt"],
    }

    class FakeJudgeLLM:
        def __init__(self):
            self.messages = None
            self.max_tokens = None

        async def chat_completion(self, *, messages, **kwargs):
            self.messages = messages
            self.max_tokens = kwargs.get("max_tokens")
            return SimpleNamespace(content='{"verdict": "CORRECT", "rationale": "supported"}')

    llm = FakeJudgeLLM()
    verdict, rationale = asyncio.run(
        mod.judge_answer(
            llm,
            case,
            "Barry Hughes discussed the evidence session in detail. " * 40,
            eval_root=tmp_path / "eval",
            semantic_mode=True,
            n_ctx=16384,
        )
    )
    assert verdict is True
    assert rationale == "supported"
    assert llm.messages is not None
    prompt_tokens = sum(mod._estimate_prompt_tokens(m["content"]) for m in llm.messages)
    assert prompt_tokens + llm.max_tokens <= 16384
    assert "truncated for judge context" in llm.messages[1]["content"]


def test_resolve_n_ctx_prefers_running_server_over_requested(monkeypatch):
    mod = _load_benchmark_module()

    async def fake_detect(_base_url):
        return 16384, "server_props"

    monkeypatch.setattr(mod, "_detect_server_n_ctx", fake_detect)
    args = SimpleNamespace(llm_base_url="http://127.0.0.1:8081", n_ctx=32768)
    n_ctx, source = asyncio.run(mod._resolve_n_ctx(args))
    assert n_ctx == 16384
    assert source == "server_props"
