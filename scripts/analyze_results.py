#!/usr/bin/env python3
"""Load all run_*.summary.json + *.jsonl files and produce:
  - results/summary_table.md
  - results/figures/compare_llm_j.png
  - results/figures/tool_usage.png
  - results/figures/token_efficiency.png
  - results/figures/mq.png
  - results/examples.md  (sample trajectories with tool calls)

Usage:
    uv run python scripts/analyze_results.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_runs() -> list[dict]:
    """Each run = one summary + all row-level results."""
    runs: list[dict] = []
    for summary_path in sorted(RESULTS_DIR.glob("*.summary.json")):
        summary = json.loads(summary_path.read_text())
        jsonl_path = summary_path.with_suffix("").with_suffix(".jsonl")
        rows: list[dict] = []
        if jsonl_path.exists():
            for line in jsonl_path.open():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        summary["_rows"] = rows
        summary["_name"] = summary_path.stem.replace(".summary", "")
        runs.append(summary)
    return runs


def label_for(run: dict) -> str:
    return f"{run.get('agent_model', '?')}\n{run.get('method', '?')}"


def _latency_per_sample(run: dict) -> float:
    n = run.get("n") or 0
    elapsed = run.get("elapsed_sec") or 0
    return (elapsed / n) if n else 0.0


def write_summary_table(runs: list[dict]) -> Path:
    lines: list[str] = []
    lines.append(
        "| # | Agent | Method | N | LLM-J | MQ | Prompt tok | Tool calls | "
        "Latency/sample (s) | Total time (s) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(runs, 1):
        lines.append(
            f"| {i} | `{r.get('agent_model')}` | {r.get('method')} | {r.get('n')} | "
            f"{r.get('llm_j', 0):.3f} | {r.get('mq', 0):.3f} | "
            f"{r.get('avg_prompt_tokens', 0):.0f} | {r.get('avg_tool_calls', 0):.2f} | "
            f"{_latency_per_sample(r):.2f} | {r.get('elapsed_sec', 0):.1f} |"
        )
    out = RESULTS_DIR / "summary_table.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def plot_latency(runs: list[dict]) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [label_for(r) for r in runs]
    latencies = [_latency_per_sample(r) for r in runs]
    bars = ax.bar(
        labels,
        latencies,
        color=["#5B8FF9", "#61DDAA", "#65789B", "#F6BD16"][: len(runs)],
    )
    ax.set_ylabel("Latency per sample (seconds)")
    ax.set_title("End-to-end latency — HotpotQA, n=100")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, s in zip(bars, latencies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            s + max(latencies) * 0.02,
            f"{s:.2f}s",
            ha="center",
            fontsize=10,
        )
    plt.xticks(fontsize=9)
    plt.tight_layout()
    out = FIG_DIR / "latency.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_llm_j(runs: list[dict]) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [label_for(r) for r in runs]
    scores = [r.get("llm_j", 0) for r in runs]
    bars = ax.bar(labels, scores, color=["#5B8FF9", "#61DDAA", "#65789B", "#F6BD16"][: len(runs)])
    ax.set_ylabel("LLM-as-Judge score (0–1)")
    ax.set_title("HotpotQA accuracy — n=100 per run")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, s in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, s + 0.02, f"{s:.3f}", ha="center", fontsize=10)
    plt.xticks(fontsize=9)
    plt.tight_layout()
    out = FIG_DIR / "compare_llm_j.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_tool_usage(runs: list[dict]) -> Path:
    """Stacked bars: per-tool avg calls for each run (only agemem runs have tools)."""
    tool_names = [
        "add_ltm",
        "update_ltm",
        "delete_ltm",
        "retrieve_stm",
        "summary_stm",
        "filter_stm",
    ]
    runs_agemem = [r for r in runs if r.get("method") == "agemem"]
    if not runs_agemem:
        return FIG_DIR / "tool_usage.png"

    avg_by_run: dict[str, dict[str, float]] = {}
    for r in runs_agemem:
        rows = r.get("_rows", [])
        per_tool = {t: [] for t in tool_names}
        for row in rows:
            counts = row.get("tool_counts", {}) or {}
            for t in tool_names:
                per_tool[t].append(counts.get(t, 0))
        avg_by_run[label_for(r)] = {t: (mean(v) if v else 0.0) for t, v in per_tool.items()}

    labels = list(avg_by_run.keys())
    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = [0.0] * len(labels)
    palette = ["#5B8FF9", "#61DDAA", "#F6BD16", "#65789B", "#7262FD", "#E8684A"]
    for ti, t in enumerate(tool_names):
        vals = [avg_by_run[l][t] for l in labels]
        ax.bar(x, vals, bottom=bottom, label=t, color=palette[ti % len(palette)])
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Avg tool calls per episode")
    ax.set_title("Tool usage breakdown (AgeMem-noRL)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIG_DIR / "tool_usage.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_token_efficiency(runs: list[dict]) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [label_for(r) for r in runs]
    prompts = [r.get("avg_prompt_tokens", 0) for r in runs]
    completions = [r.get("avg_completion_tokens", 0) for r in runs]
    x = list(range(len(labels)))
    ax.bar(x, prompts, label="prompt", color="#5B8FF9")
    ax.bar(x, completions, bottom=prompts, label="completion", color="#F6BD16")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Avg tokens per episode")
    ax.set_title("Token usage per episode")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        ax.text(i, p + c + 100, f"{p+c:,.0f}", ha="center", fontsize=9)
    plt.tight_layout()
    out = FIG_DIR / "token_efficiency.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_mq(runs: list[dict]) -> Path:
    """Only agemem runs have non-zero MQ (no-memory stores nothing)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    runs_agemem = [r for r in runs if r.get("method") == "agemem"]
    labels = [label_for(r) for r in runs_agemem]
    mq = [r.get("mq", 0) for r in runs_agemem]
    bars = ax.bar(labels, mq, color=["#61DDAA", "#F6BD16"][: len(labels)])
    ax.set_ylabel("Memory Quality (token overlap proxy)")
    ax.set_title("MQ — stored LTM vs. supporting facts")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, s in zip(bars, mq):
        ax.text(bar.get_x() + bar.get_width() / 2, s + 0.02, f"{s:.3f}", ha="center", fontsize=10)
    plt.tight_layout()
    out = FIG_DIR / "mq.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def dump_examples(runs: list[dict], n: int = 3) -> Path:
    """Pick n ids that appear in ALL runs so we can compare side-by-side."""
    id_sets = [set(row["id"] for row in r.get("_rows", [])) for r in runs]
    common: set[str] = set.intersection(*id_sets) if id_sets else set()
    primary_order = [row["id"] for row in runs[0].get("_rows", []) if row["id"] in common]

    by_id: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in runs:
        run_key = label_for(r).replace("\n", " / ")
        for row in r.get("_rows", []):
            if row["id"] in common:
                by_id[row["id"]][run_key] = row

    lines: list[str] = ["# HotpotQA example trajectories", ""]
    ordered_ids = primary_order[:n]
    for i, qid in enumerate(ordered_ids, 1):
        by_run = by_id[qid]
        any_row = next(iter(by_run.values()))
        lines.append(f"## Example {i} — id `{qid}`")
        lines.append("")
        lines.append(f"**Question:** {any_row['question']}")
        lines.append("")
        lines.append(f"**Gold answer:** `{any_row['gold']}`")
        lines.append("")
        for run_key, row in sorted(by_run.items()):
            lines.append(f"### Run: {run_key}")
            lines.append("")
            lines.append(f"- Prediction: `{row.get('prediction', '')}`")
            lines.append(f"- LLM-J score: {row.get('llm_j', 0):.2f}  (reason: {row.get('judge_reason', '')})")
            lines.append(f"- MQ: {row.get('mq', 0):.2f}  / LTM size: {row.get('ltm_size', 0)}")
            counts = row.get("tool_counts", {}) or {}
            if counts:
                tool_line = ", ".join(f"{k}={v}" for k, v in counts.items())
                lines.append(f"- Tool calls: {tool_line}")
            lines.append(f"- Prompt tokens: {row.get('prompt_tokens', 0):,} / Completion: {row.get('completion_tokens', 0):,}")
            lines.append("")
    out = RESULTS_DIR / "examples.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def main() -> None:
    runs = load_runs()
    if not runs:
        print("No *.summary.json files in results/. Run evaluations first.")
        return
    print(f"Loaded {len(runs)} run(s):")
    for r in runs:
        print(f"  - {label_for(r).replace(chr(10), ' / ')}  n={r.get('n')}  J={r.get('llm_j', 0):.3f}")
    tbl = write_summary_table(runs)
    f1 = plot_llm_j(runs)
    f2 = plot_tool_usage(runs)
    f3 = plot_token_efficiency(runs)
    f4 = plot_mq(runs)
    f5 = plot_latency(runs)
    ex = dump_examples(runs)
    print(f"\nWrote:\n  {tbl}\n  {f1}\n  {f2}\n  {f3}\n  {f4}\n  {f5}\n  {ex}")


if __name__ == "__main__":
    main()
