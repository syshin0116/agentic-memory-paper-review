from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field


@dataclass
class STMItem:
    id: str
    content: str
    source: str = "observation"
    created_at: float = field(default_factory=time.time)


class STMBuffer:
    """Short-term memory buffer C_t — the active context the agent is reasoning over."""

    def __init__(self) -> None:
        self._items: list[STMItem] = []

    def add_observation(self, content: str, source: str = "observation") -> STMItem:
        item = STMItem(id=uuid.uuid4().hex[:8], content=content.strip(), source=source)
        self._items.append(item)
        return item

    def add_retrieved(self, content: str, ltm_id: str) -> STMItem:
        item = STMItem(id=uuid.uuid4().hex[:8], content=content.strip(), source=f"ltm:{ltm_id}")
        self._items.append(item)
        return item

    def all(self) -> list[STMItem]:
        return list(self._items)

    def filter_out(self, predicate) -> int:
        before = len(self._items)
        self._items = [i for i in self._items if not predicate(i)]
        return before - len(self._items)

    def replace_all(self, items: list[STMItem]) -> None:
        self._items = list(items)

    def clear(self) -> None:
        self._items = []

    def render(self) -> str:
        if not self._items:
            return "(empty)"
        return "\n".join(f"[{i.id}] ({i.source}) {i.content}" for i in self._items)

    def __len__(self) -> int:
        return len(self._items)
