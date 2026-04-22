from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HotpotExample:
    id: str
    question: str
    answer: str
    supporting_facts: list[str]
    distractor_paragraphs: list[str]

    @property
    def stage1_material(self) -> str:
        return "\n\n".join(f"- {s}" for s in self.supporting_facts)

    @property
    def stage2_material(self) -> str:
        return "\n\n".join(self.distractor_paragraphs)

    @property
    def all_context(self) -> str:
        return self.stage1_material + "\n\n" + self.stage2_material


def _format_paragraph(title: str, sentences: list[str]) -> str:
    body = " ".join(s.strip() for s in sentences).strip()
    return f"{title}: {body}"


def load_hotpotqa(
    split: str = "validation",
    subset: str = "distractor",
    limit: int | None = None,
) -> list[HotpotExample]:
    """Load HotpotQA examples and split each into supporting vs. distractor paragraphs.

    Supporting facts drive Stage 1 (LTM construction).
    Distractor paragraphs drive Stage 2 (STM control under distractors).
    """
    from datasets import load_dataset

    ds = load_dataset("hotpot_qa", subset, split=split, trust_remote_code=True)
    out: list[HotpotExample] = []
    for row in ds:
        if limit is not None and len(out) >= limit:
            break
        sf = row["supporting_facts"]
        support_keys: set[tuple[str, int]] = set(zip(sf["title"], sf["sent_id"]))

        context = row["context"]
        titles = context["title"]
        sentences_list = context["sentences"]

        support_facts: list[str] = []
        distractor_paras: list[str] = []

        for title, sents in zip(titles, sentences_list):
            supporting_sents = [
                sents[idx]
                for t, idx in support_keys
                if t == title and 0 <= idx < len(sents)
            ]
            if supporting_sents:
                support_facts.append(_format_paragraph(title, supporting_sents))
            else:
                distractor_paras.append(_format_paragraph(title, sents))

        out.append(
            HotpotExample(
                id=row["id"],
                question=row["question"],
                answer=row["answer"],
                supporting_facts=support_facts,
                distractor_paragraphs=distractor_paras,
            )
        )
    return out
