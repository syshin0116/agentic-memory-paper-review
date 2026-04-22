from __future__ import annotations

import json
import re

from agemem.llm import make_chat_model

_JUDGE_SYSTEM = """You are an exacting grader for short-answer QA.
Given a question, a gold answer, and a predicted answer, return JSON with:
  - "score": float in [0, 1] (1 means semantically equivalent to the gold answer, 0 means wrong)
  - "reason": short string
Grading rules:
  - Minor paraphrases, aliases, and punctuation differences → full credit.
  - Partial matches (missing entities, wrong polarity, hallucinated add-ons) → proportional credit.
  - Empty / refusal / off-topic → 0.
Output ONLY valid JSON, no prose."""


def judge_answer(
    question: str,
    gold: str,
    prediction: str,
    judge_model: str = "gpt-5.4",
) -> dict:
    if not prediction.strip():
        return {"score": 0.0, "reason": "empty prediction"}

    llm = make_chat_model(judge_model, temperature=0.0)
    msg = llm.invoke(
        [
            {"role": "system", "content": _JUDGE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Gold: {gold}\n"
                    f"Predicted: {prediction}\n"
                    "Respond with JSON only."
                ),
            },
        ]
    )
    return _parse_json(str(msg.content))


def _parse_json(text: str) -> dict:
    text = text.strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    payload = match.group(0) if match else text
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return {"score": 0.0, "reason": f"unparseable judge response: {text[:200]}"}
    try:
        score = float(data.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    return {"score": max(0.0, min(1.0, score)), "reason": str(data.get("reason", ""))}
