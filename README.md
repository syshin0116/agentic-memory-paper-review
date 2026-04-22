# AgeMem Reproduction (noRL, OpenAI)

Reproduction of **AgeMem: Agentic Memory — Learning Unified Long-Term and Short-Term Memory Management for Large Language Model Agents** ([arxiv 2601.01885](https://arxiv.org/abs/2601.01885), Yu et al., 2026.01).

Scope: `AgeMem-noRL` ablation variant only — tool-based LTM/STM interface + prompting, no RL fine-tuning. Agent backbone replaced with OpenAI `gpt-5.4-mini` in place of Qwen. Benchmark limited to **HotpotQA**.

> Not to be confused with A-Mem (arxiv 2502.12110) — different paper.

## Setup

```bash
uv sync --extra dev
cp .env.example .env
# edit .env and set OPENAI_API_KEY
```

## Run evaluation

```bash
# Smoke test (5 samples)
uv run agemem-eval --method agemem --n-samples 5

# Baseline (no memory)
uv run agemem-eval --method no_memory --n-samples 5

# Full dev set
uv run agemem-eval --method agemem --n-samples 500 --out results/agemem.jsonl
```

## Methods compared

| method | description |
|---|---|
| `no_memory` | direct QA with all paragraphs in context, no memory tools |
| `agemem` | 6 memory tools (LTM: ADD/UPDATE/DELETE, STM: RETRIEVE/SUMMARY/FILTER), 3-stage flow |

## Metrics

- **LLM-J** — LLM-as-Judge score (0–1) via `gpt-5.4`
- **MQ** — Memory Quality: relevance of stored LTM to supporting facts
- **TN** — average prompt token count
- **TC** — average tool calls per episode

## Layout

```
src/agemem/
  tools/        # LTM (add/update/delete), STM (retrieve/summary/filter)
  memory/       # LTM store, STM buffer
  agent/        # LangGraph + prompts
  baselines/    # no_memory
  eval/         # HotpotQA loader, judge, metrics
scripts/
  run_eval.py
tests/
```
