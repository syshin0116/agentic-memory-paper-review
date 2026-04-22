from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agemem.agent.prompts import SYSTEM_BASE, STAGE1_USER, STAGE2_USER, STAGE3_USER
from agemem.llm import make_chat_model
from agemem.memory import LTMStore, STMBuffer
from agemem.tools import build_ltm_tools, build_stm_tools


@dataclass
class EpisodeResult:
    answer: str
    ltm_snapshot: list[dict]
    tool_counts: dict[str, int]
    total_prompt_tokens: int
    total_completion_tokens: int
    trace: list[dict] = field(default_factory=list)


class AgeMemAgent:
    """noRL AgeMem agent — a tool-calling loop around a chat model.

    Implements the three-stage flow from Section 3.3 of the paper:
      Stage 1: agent ingests Stage-1 material and writes salient facts to LTM.
      Stage 2: STM (context) is reset. Agent sees distractors and must filter/summarize.
      Stage 3: agent receives the question, retrieves from LTM, then answers.
    """

    def __init__(
        self,
        agent_model: str = "gpt-5.4-mini",
        temperature: float = 0.3,
        max_iterations_per_stage: int = 8,
        summarizer_model: str | None = None,
    ) -> None:
        self.llm = make_chat_model(agent_model, temperature=temperature)
        self.summarizer = (
            make_chat_model(summarizer_model, temperature=0.0)
            if summarizer_model
            else self.llm
        )
        self.max_iter = max_iterations_per_stage

    def run(
        self,
        stage1_material: str,
        stage2_material: str,
        question: str,
    ) -> EpisodeResult:
        ltm = LTMStore()
        stm = STMBuffer()
        counter: dict[str, int] = {}

        ltm_tools = build_ltm_tools(ltm, counter)
        stm_tools = build_stm_tools(ltm, stm, counter, summarizer=self.summarizer)
        all_tools = ltm_tools + stm_tools
        tools_by_name = {t.name: t for t in all_tools}
        llm_with_tools = self.llm.bind_tools(all_tools)

        usage = {"prompt": 0, "completion": 0}
        trace: list[dict] = []

        self._run_stage(
            llm_with_tools,
            tools_by_name,
            stm,
            messages=[
                SystemMessage(content=SYSTEM_BASE),
                HumanMessage(content=STAGE1_USER.format(material=stage1_material)),
            ],
            stage_name="stage1",
            usage=usage,
            trace=trace,
            seed_stm=stage1_material,
        )

        stm.clear()

        self._run_stage(
            llm_with_tools,
            tools_by_name,
            stm,
            messages=[
                SystemMessage(content=SYSTEM_BASE),
                HumanMessage(content=STAGE2_USER.format(material=stage2_material)),
            ],
            stage_name="stage2",
            usage=usage,
            trace=trace,
            seed_stm=stage2_material,
        )

        answer_text = self._run_stage(
            llm_with_tools,
            tools_by_name,
            stm,
            messages=[
                SystemMessage(content=SYSTEM_BASE),
                HumanMessage(content=STAGE3_USER.format(question=question)),
            ],
            stage_name="stage3",
            usage=usage,
            trace=trace,
            capture_final=True,
        )

        return EpisodeResult(
            answer=_extract_answer(answer_text or ""),
            ltm_snapshot=ltm.snapshot(),
            tool_counts=counter,
            total_prompt_tokens=usage["prompt"],
            total_completion_tokens=usage["completion"],
            trace=trace,
        )

    def _run_stage(
        self,
        llm_with_tools,
        tools_by_name: dict[str, Any],
        stm: STMBuffer,
        messages: list,
        stage_name: str,
        usage: dict[str, int],
        trace: list[dict],
        seed_stm: str | None = None,
        capture_final: bool = False,
    ) -> str | None:
        if seed_stm:
            stm.add_observation(seed_stm, source=f"{stage_name}_material")

        final_text: str | None = None
        for step in range(self.max_iter):
            response: AIMessage = llm_with_tools.invoke(messages)
            _accumulate_usage(response, usage)
            messages.append(response)
            trace.append(
                {
                    "stage": stage_name,
                    "step": step,
                    "content": response.content,
                    "tool_calls": [
                        {"name": tc["name"], "args": tc.get("args", {})}
                        for tc in (response.tool_calls or [])
                    ],
                }
            )

            if response.tool_calls:
                for tc in response.tool_calls:
                    tool = tools_by_name.get(tc["name"])
                    if tool is None:
                        result = f"Unknown tool: {tc['name']}"
                    else:
                        try:
                            result = tool.invoke(tc.get("args", {}))
                        except Exception as exc:
                            result = f"Tool error: {exc!r}"
                    messages.append(
                        ToolMessage(content=str(result), tool_call_id=tc["id"])
                    )
                continue

            text = (response.content or "").strip()
            if capture_final:
                final_text = text
            if text.endswith("DONE") or "ANSWER:" in text:
                break
            if not response.tool_calls and capture_final:
                break
            if not response.tool_calls:
                break
        return final_text


def _accumulate_usage(response: AIMessage, usage: dict[str, int]) -> None:
    meta = getattr(response, "usage_metadata", None) or {}
    usage["prompt"] += int(meta.get("input_tokens", 0) or 0)
    usage["completion"] += int(meta.get("output_tokens", 0) or 0)


def _extract_answer(text: str) -> str:
    if "ANSWER:" in text:
        return text.split("ANSWER:", 1)[1].strip().splitlines()[0].strip()
    return text.strip().splitlines()[-1].strip() if text else ""


def run_agemem_episode(
    stage1_material: str,
    stage2_material: str,
    question: str,
    agent_model: str = "gpt-5.4-mini",
) -> EpisodeResult:
    return AgeMemAgent(agent_model=agent_model).run(
        stage1_material=stage1_material,
        stage2_material=stage2_material,
        question=question,
    )
