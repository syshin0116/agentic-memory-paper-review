from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agemem.agent.graph import EpisodeResult, _accumulate_usage, _extract_answer
from agemem.llm import make_chat_model

_SYSTEM = (
    "You are a careful QA assistant. Read the provided context paragraphs and answer the "
    "question. Put the final answer on the LAST line prefixed with exactly: ANSWER:"
)


class NoMemoryAgent:
    """Baseline: single-shot QA with all context paragraphs concatenated, no memory tools."""

    def __init__(self, agent_model: str = "gpt-5.4-mini", temperature: float = 0.3) -> None:
        self.llm = make_chat_model(agent_model, temperature=temperature)

    def run(
        self,
        stage1_material: str,
        stage2_material: str,
        question: str,
    ) -> EpisodeResult:
        usage = {"prompt": 0, "completion": 0}
        full_context = (stage1_material + "\n\n" + stage2_material).strip()

        messages = [
            SystemMessage(content=_SYSTEM),
            HumanMessage(
                content=f"Context:\n{full_context}\n\nQuestion: {question}"
            ),
        ]
        response: AIMessage = self.llm.invoke(messages)
        _accumulate_usage(response, usage)
        text = str(response.content or "")

        return EpisodeResult(
            answer=_extract_answer(text),
            ltm_snapshot=[],
            tool_counts={},
            total_prompt_tokens=usage["prompt"],
            total_completion_tokens=usage["completion"],
            trace=[{"stage": "single_shot", "content": text}],
        )


def run_no_memory_episode(
    stage1_material: str,
    stage2_material: str,
    question: str,
    agent_model: str = "gpt-5.4-mini",
) -> EpisodeResult:
    return NoMemoryAgent(agent_model=agent_model).run(
        stage1_material=stage1_material,
        stage2_material=stage2_material,
        question=question,
    )
