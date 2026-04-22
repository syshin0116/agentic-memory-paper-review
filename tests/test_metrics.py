from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agemem.eval.metrics import aggregate_metrics, memory_quality


def test_memory_quality_zero_when_empty():
    assert memory_quality([], ["fact"]) == 0.0
    assert memory_quality([{"content": "x"}], []) == 0.0


def test_memory_quality_full_overlap():
    snap = [{"content": "Paris is the capital of France."}]
    facts = ["Paris is the capital of France."]
    assert memory_quality(snap, facts) == 1.0


def test_memory_quality_partial_overlap():
    snap = [{"content": "Paris capital"}]
    facts = ["Paris is the capital of France."]
    score = memory_quality(snap, facts)
    assert 0.0 < score < 1.0


def test_aggregate_metrics_empty():
    summary = aggregate_metrics([])
    assert summary["n"] == 0


def test_aggregate_metrics_basic():
    rows = [
        {
            "llm_j": 1.0,
            "mq": 0.5,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "tool_counts": {"add_ltm": 2, "retrieve_stm": 1},
        },
        {
            "llm_j": 0.0,
            "mq": 0.0,
            "prompt_tokens": 50,
            "completion_tokens": 10,
            "tool_counts": {},
        },
    ]
    summary = aggregate_metrics(rows)
    assert summary["n"] == 2
    assert summary["llm_j"] == 0.5
    assert summary["avg_tool_calls"] == 1.5
