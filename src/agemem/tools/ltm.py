from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agemem.memory import LTMStore


class AddLTMArgs(BaseModel):
    content: str = Field(
        description="A self-contained fact or piece of knowledge to store in long-term memory."
    )


class UpdateLTMArgs(BaseModel):
    entry_id: str = Field(description="The 8-char id of the LTM entry to modify.")
    content: str = Field(description="The new content that replaces the existing entry.")


class DeleteLTMArgs(BaseModel):
    entry_id: str = Field(description="The 8-char id of the LTM entry to remove.")


def build_ltm_tools(store: LTMStore, counter: dict[str, int]) -> list[StructuredTool]:
    """Return ADD / UPDATE / DELETE tools bound to `store`.

    `counter` is a shared mutable dict that records per-tool invocation counts —
    used for metrics (TC in paper).
    """

    def _add(content: str) -> str:
        entry = store.add(content)
        counter["add_ltm"] = counter.get("add_ltm", 0) + 1
        return f"Stored to LTM as [{entry.id}]."

    def _update(entry_id: str, content: str) -> str:
        entry = store.update(entry_id, content)
        counter["update_ltm"] = counter.get("update_ltm", 0) + 1
        if entry is None:
            return f"No LTM entry with id [{entry_id}]. Nothing updated."
        return f"Updated LTM entry [{entry.id}]."

    def _delete(entry_id: str) -> str:
        ok = store.delete(entry_id)
        counter["delete_ltm"] = counter.get("delete_ltm", 0) + 1
        return f"Deleted [{entry_id}]." if ok else f"No LTM entry with id [{entry_id}]."

    return [
        StructuredTool.from_function(
            func=_add,
            name="add_memory",
            description=(
                "Add a salient, self-contained fact to long-term memory (LTM). "
                "Use for information you may need later across the task."
            ),
            args_schema=AddLTMArgs,
        ),
        StructuredTool.from_function(
            func=_update,
            name="update_memory",
            description="Modify the content of an existing LTM entry by id.",
            args_schema=UpdateLTMArgs,
        ),
        StructuredTool.from_function(
            func=_delete,
            name="delete_memory",
            description="Remove an incorrect or outdated LTM entry by id.",
            args_schema=DeleteLTMArgs,
        ),
    ]
