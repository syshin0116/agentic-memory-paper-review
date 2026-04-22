#!/usr/bin/env python3
"""Evaluate AgeMem-noRL (or the no-memory baseline) on HotpotQA.

Usage:
    python scripts/run_eval.py --method agemem --n-samples 20
    python scripts/run_eval.py --method no_memory --n-samples 20 --out results/baseline.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agemem.agent import run_agemem_episode
from agemem.baselines import run_no_memory_episode
from agemem.eval import aggregate_metrics, judge_answer, load_hotpotqa, memory_quality


def main() -> None:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["agemem", "no_memory"], default="agemem")
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--split", default=os.getenv("HOTPOTQA_SPLIT", "validation"))
    parser.add_argument("--subset", default=os.getenv("HOTPOTQA_SUBSET", "distractor"))
    parser.add_argument("--agent-model", default=os.getenv("AGENT_MODEL", "gpt-5.4-mini"))
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "gpt-5.4"))
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM judge (dry run)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip examples whose id is already present in --out (append mode)",
    )
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set (check .env)", file=sys.stderr)
        sys.exit(2)

    print(f"Loading HotpotQA ({args.subset} / {args.split}, {args.n_samples} samples)…")
    examples = load_hotpotqa(split=args.split, subset=args.subset, limit=args.n_samples)
    print(f"Loaded {len(examples)} examples.")

    out_path = Path(args.out) if args.out else None
    done_ids: set[str] = set()
    rows: list[dict] = []
    if out_path and args.resume and out_path.exists():
        for line in out_path.open():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done_ids.add(row["id"])
            rows.append(row)
        print(f"Resume: {len(done_ids)} already-completed ids found in {out_path.name}")

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if args.resume and out_path.exists() else "w"
        out_fh = out_path.open(mode)
    else:
        out_fh = None

    start = time.time()
    for ex in tqdm(examples, desc=args.method):
        if ex.id in done_ids:
            continue
        try:
            if args.method == "agemem":
                result = run_agemem_episode(
                    ex.stage1_material, ex.stage2_material, ex.question, agent_model=args.agent_model
                )
            else:
                result = run_no_memory_episode(
                    ex.stage1_material, ex.stage2_material, ex.question, agent_model=args.agent_model
                )
        except Exception as exc:
            print(f"[episode failure on {ex.id}] {exc!r}", file=sys.stderr)
            continue

        if args.skip_judge:
            judge = {"score": 0.0, "reason": "skipped"}
        else:
            judge = judge_answer(ex.question, ex.answer, result.answer, judge_model=args.judge_model)

        mq = memory_quality(result.ltm_snapshot, ex.supporting_facts)

        row = {
            "id": ex.id,
            "question": ex.question,
            "gold": ex.answer,
            "prediction": result.answer,
            "llm_j": judge["score"],
            "judge_reason": judge.get("reason", ""),
            "mq": mq,
            "prompt_tokens": result.total_prompt_tokens,
            "completion_tokens": result.total_completion_tokens,
            "tool_counts": result.tool_counts,
            "ltm_size": len(result.ltm_snapshot),
        }
        rows.append(row)
        if out_fh:
            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_fh.flush()

    if out_fh:
        out_fh.close()

    elapsed = time.time() - start
    summary = aggregate_metrics(rows)
    summary["method"] = args.method
    summary["agent_model"] = args.agent_model
    summary["judge_model"] = args.judge_model
    summary["elapsed_sec"] = round(elapsed, 1)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))

    if out_path:
        summary_path = out_path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"\nWrote {out_path} and {summary_path}")


if __name__ == "__main__":
    main()
