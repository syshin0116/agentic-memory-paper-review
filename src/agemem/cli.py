"""Thin wrapper so `uv run agemem-eval ...` works as a console script."""
from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_eval.py"
    runpy.run_path(str(script), run_name="__main__")
