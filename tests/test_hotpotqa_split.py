"""Unit test for the hotpot split logic — exercises _format_paragraph without needing HF network."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agemem.eval.hotpotqa import HotpotExample, _format_paragraph


def test_format_paragraph():
    out = _format_paragraph("Muse", ["Muse is a band.", " They have three members."])
    assert out.startswith("Muse:")
    assert "three members" in out


def test_hotpot_example_stage_materials():
    ex = HotpotExample(
        id="x",
        question="q?",
        answer="a",
        supporting_facts=["Muse: Three members.", "Raconteurs: Four members."],
        distractor_paragraphs=["Noise: irrelevant"],
    )
    assert "Three members" in ex.stage1_material
    assert "Noise" in ex.stage2_material
    assert "Three members" in ex.all_context
    assert "Noise" in ex.all_context
