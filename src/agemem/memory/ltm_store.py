from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field


@dataclass
class LTMEntry:
    id: str
    content: str
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class LTMStore:
    """Persistent long-term memory store M_t.

    Minimal list-backed implementation — enough for HotpotQA scale (tens of entries
    per episode). A vector index can replace this later without changing the tool API.
    """

    def __init__(self) -> None:
        self._entries: dict[str, LTMEntry] = {}

    def add(self, content: str) -> LTMEntry:
        entry_id = uuid.uuid4().hex[:8]
        entry = LTMEntry(id=entry_id, content=content.strip())
        self._entries[entry_id] = entry
        return entry

    def update(self, entry_id: str, content: str) -> LTMEntry | None:
        entry = self._entries.get(entry_id)
        if entry is None:
            return None
        entry.content = content.strip()
        entry.updated_at = time.time()
        return entry

    def delete(self, entry_id: str) -> bool:
        return self._entries.pop(entry_id, None) is not None

    def get(self, entry_id: str) -> LTMEntry | None:
        return self._entries.get(entry_id)

    def all(self) -> list[LTMEntry]:
        return list(self._entries.values())

    def search(self, query: str, top_k: int = 5) -> list[LTMEntry]:
        q = query.lower()
        scored = [
            (sum(1 for tok in q.split() if tok in e.content.lower()), e)
            for e in self._entries.values()
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for score, e in scored[:top_k] if score > 0]

    def __len__(self) -> int:
        return len(self._entries)

    def snapshot(self) -> list[dict]:
        return [
            {"id": e.id, "content": e.content, "created_at": e.created_at}
            for e in self._entries.values()
        ]
