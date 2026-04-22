from __future__ import annotations

from statistics import mean


def _tokenize(text: str) -> set[str]:
    return {t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if t}


def memory_quality(ltm_snapshot: list[dict], supporting_facts: list[str]) -> float:
    """MQ (Section 4.2): avg fraction of each supporting fact's content tokens that appear
    in the union of stored LTM entries. Cheap proxy; the paper uses an LLM judge, but this
    gives a deterministic sanity check. Swap in `judge_memory_quality` for a closer match.
    """
    if not supporting_facts:
        return 0.0
    ltm_text = " ".join(e["content"] for e in ltm_snapshot).lower()
    ltm_tokens = _tokenize(ltm_text)
    scores: list[float] = []
    for fact in supporting_facts:
        fact_tokens = _tokenize(fact)
        if not fact_tokens:
            continue
        overlap = len(fact_tokens & ltm_tokens) / len(fact_tokens)
        scores.append(overlap)
    return mean(scores) if scores else 0.0


def aggregate_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {
            "n": 0,
            "llm_j": 0.0,
            "mq": 0.0,
            "avg_prompt_tokens": 0.0,
            "avg_completion_tokens": 0.0,
            "avg_tool_calls": 0.0,
        }
    return {
        "n": len(rows),
        "llm_j": mean(r["llm_j"] for r in rows),
        "mq": mean(r["mq"] for r in rows),
        "avg_prompt_tokens": mean(r.get("prompt_tokens", 0) for r in rows),
        "avg_completion_tokens": mean(r.get("completion_tokens", 0) for r in rows),
        "avg_tool_calls": mean(sum(r.get("tool_counts", {}).values()) for r in rows),
    }
