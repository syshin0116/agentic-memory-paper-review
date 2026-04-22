"""Tool-level tests — no API calls required."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agemem.memory import LTMStore, STMBuffer
from agemem.tools import build_ltm_tools, build_stm_tools


def test_ltm_add_update_delete():
    store = LTMStore()
    counter: dict[str, int] = {}
    add, update, delete = build_ltm_tools(store, counter)

    msg = add.invoke({"content": "Paris is the capital of France."})
    assert "Stored to LTM as" in msg
    assert len(store) == 1
    entry_id = store.all()[0].id

    upd_msg = update.invoke({"entry_id": entry_id, "content": "Paris is in France."})
    assert "Updated" in upd_msg
    assert store.get(entry_id).content == "Paris is in France."

    del_msg = delete.invoke({"entry_id": entry_id})
    assert "Deleted" in del_msg
    assert len(store) == 0

    assert counter == {"add_ltm": 1, "update_ltm": 1, "delete_ltm": 1}


def test_stm_retrieve_pulls_from_ltm_into_buffer():
    ltm = LTMStore()
    stm = STMBuffer()
    counter: dict[str, int] = {}

    ltm.add("Muse has three members.")
    ltm.add("The Raconteurs has four members.")

    retrieve, summary, filt = build_stm_tools(ltm, stm, counter, summarizer=None)

    result = retrieve.invoke({"query": "members Muse band", "top_k": 2})
    assert "members" in result.lower()
    assert len(stm) >= 1


def test_stm_filter_drops_items():
    ltm = LTMStore()
    stm = STMBuffer()
    counter: dict[str, int] = {}
    stm.add_observation("Narcissus is a band")
    stm.add_observation("Sundae Club is unrelated noise")

    retrieve, summary, filt = build_stm_tools(ltm, stm, counter, summarizer=None)
    msg = filt.invoke({"keep_keywords": [], "drop_keywords": ["Sundae"]})
    assert "removed 1" in msg
    assert len(stm) == 1


def test_stm_summary_stub_runs_without_llm():
    ltm = LTMStore()
    stm = STMBuffer()
    counter: dict[str, int] = {}
    stm.add_observation("Fact A is important.")
    stm.add_observation("Fact B is also important.")

    retrieve, summary, filt = build_stm_tools(ltm, stm, counter, summarizer=None)
    msg = summary.invoke({"instruction": "keep facts"})
    assert "Summarized" in msg
    assert len(stm) == 1
