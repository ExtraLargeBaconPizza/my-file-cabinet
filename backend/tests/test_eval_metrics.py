from __future__ import annotations

import importlib.util
from pathlib import Path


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
