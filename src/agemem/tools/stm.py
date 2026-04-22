from __future__ import annotations

from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agemem.memory import LTMStore, STMBuffer


class RetrieveArgs(BaseModel):
    query: str = Field(description="A natural-language query for what you want to pull from LTM.")
    top_k: int = Field(default=5, description="How many entries to return at most.")


class SummaryArgs(BaseModel):
    instruction: str = Field(
        default="Summarize the current context, preserving facts relevant to the task.",
        description="Guidance on what to focus on when summarizing.",
    )


class FilterArgs(BaseModel):
    keep_keywords: list[str] = Field(
        default_factory=list,
        description="Keywords that MUST appear in a context item for it to be kept.",
    )
    drop_keywords: list[str] = Field(
        default_factory=list,
        description="Keywords that cause a context item to be dropped if present.",
    )


def build_stm_tools(
    ltm: LTMStore,
    stm: STMBuffer,
    counter: dict[str, int],
    summarizer: ChatOpenAI | None = None,
) -> list[StructuredTool]:
    def _retrieve(query: str, top_k: int = 5) -> str:
        counter["retrieve_stm"] = counter.get("retrieve_stm", 0) + 1
        hits = ltm.search(query, top_k=top_k)
        if not hits:
            return "(no relevant LTM entries found)"
        for h in hits:
            stm.add_retrieved(h.content, ltm_id=h.id)
        return "Retrieved into context:\n" + "\n".join(
            f"- [{h.id}] {h.content}" for h in hits
        )

    def _summary(instruction: str) -> str:
        counter["summary_stm"] = counter.get("summary_stm", 0) + 1
        if len(stm) == 0:
            return "(context is empty — nothing to summarize)"
        if summarizer is None:
            joined = "\n".join(f"- {i.content}" for i in stm.all())
            first_sentence = joined.split(".")[0][:400]
            stm.clear()
            stm.add_observation(first_sentence, source="summary")
            return f"Summarized (stub): {first_sentence}"
        body = "\n".join(f"- {i.content}" for i in stm.all())
        msg = summarizer.invoke(
            [
                {"role": "system", "content": "You compress context while preserving salient facts."},
                {"role": "user", "content": f"{instruction}\n\nContext:\n{body}"},
            ]
        )
        summary_text = str(msg.content).strip()
        stm.clear()
        stm.add_observation(summary_text, source="summary")
        return f"Summarized context:\n{summary_text}"

    def _filter(keep_keywords: list[str], drop_keywords: list[str]) -> str:
        counter["filter_stm"] = counter.get("filter_stm", 0) + 1
        keep_lower = [k.lower() for k in keep_keywords]
        drop_lower = [k.lower() for k in drop_keywords]

        def _should_drop(item) -> bool:
            c = item.content.lower()
            if drop_lower and any(k in c for k in drop_lower):
                return True
            if keep_lower and not any(k in c for k in keep_lower):
                return True
            return False

        removed = stm.filter_out(_should_drop)
        return f"Filtered context — removed {removed} item(s), {len(stm)} remain."

    return [
        StructuredTool.from_function(
            func=_retrieve,
            name="retrieve_memory",
            description=(
                "Retrieve entries from LTM into the current context by a natural-language query. "
                "Use before answering any question that depends on earlier stored knowledge."
            ),
            args_schema=RetrieveArgs,
        ),
        StructuredTool.from_function(
            func=_summary,
            name="summarize_context",
            description=(
                "Compress the current STM context into a shorter summary, preserving task-relevant facts."
            ),
            args_schema=SummaryArgs,
        ),
        StructuredTool.from_function(
            func=_filter,
            name="filter_context",
            description=(
                "Drop irrelevant or distractor items from the current STM context. "
                "Keep items matching keep_keywords; drop any matching drop_keywords."
            ),
            args_schema=FilterArgs,
        ),
    ]
