"""Lightweight cross-session long-term memory store with bilingual lexical recall.

Design rationale:
- Uses pure stdlib lexical matching (CJK character bigrams + lowercase ASCII word
  tokens) so Chinese and English memories can be recalled deterministically with
  zero embedding/vector-DB dependencies.
- Persists memory entries atomically via sibling temp file + os.replace() to keep
  the JSON list intact across concurrent or interrupted runs.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_EN_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "i",
        "is",
        "am",
        "are",
        "was",
        "were",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "and",
        "or",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokenize(text: str) -> set[str]:
    """Extract CJK character bigrams and lowercase alphanumeric word tokens."""
    tokens: set[str] = set()
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            tokens.add(run)
        else:
            for idx in range(len(run) - 1):
                tokens.add(run[idx : idx + 2])

    words = _WORD_RE.findall(text.lower())
    filtered_words = [word for word in words if word not in _EN_STOPWORDS]
    tokens.update(filtered_words if filtered_words else words)
    return tokens


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    """Atomically write JSON via a sibling temp file and os.replace()."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = target_path.parent / tmp_name
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass(slots=True)
class MemoryEntry:
    """Single cross-session user memory record."""

    id: str
    user_id: str
    content: str
    tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "content": self.content,
            "tags": list(self.tags),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryEntry":
        raw_tags = data.get("tags")
        tags = [str(tag).strip() for tag in raw_tags if str(tag).strip()] if isinstance(raw_tags, list) else []
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:12]),
            user_id=str(data.get("user_id") or "default"),
            content=str(data.get("content", "")),
            tags=tags,
            created_at=str(data.get("created_at") or _utc_now_iso()),
        )


class MemoryStore:
    """JSON-backed cross-session memory store partitioned logically by user_id."""

    def __init__(self, memory_file: Path | str) -> None:
        self.memory_file = Path(memory_file)

    def _load_all(self) -> list[MemoryEntry]:
        if not self.memory_file.is_file():
            return []
        try:
            text = self.memory_file.read_text(encoding="utf-8").strip()
            if not text:
                return []
            raw = json.loads(text)
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        return [MemoryEntry.from_dict(item) for item in raw if isinstance(item, dict)]

    def _save_all(self, entries: list[MemoryEntry]) -> None:
        _atomic_write_json(self.memory_file, [entry.to_dict() for entry in entries])

    def remember(
        self,
        content: str,
        *,
        user_id: str = "default",
        tags: list[str] | None = None,
    ) -> MemoryEntry:
        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("Memory content cannot be empty.")

        clean_tags: list[str] = []
        seen_tags: set[str] = set()
        for tag in tags or []:
            normalized = str(tag).strip()
            if normalized and normalized not in seen_tags:
                seen_tags.add(normalized)
                clean_tags.append(normalized)

        entry = MemoryEntry(
            id=uuid.uuid4().hex[:12],
            user_id=user_id,
            content=cleaned_content,
            tags=clean_tags,
        )
        entries = self._load_all()
        entries.append(entry)
        self._save_all(entries)
        return entry

    def list_memories(self, *, user_id: str = "default") -> list[MemoryEntry]:
        return [entry for entry in self._load_all() if entry.user_id == user_id]

    def recall(
        self,
        query: str,
        *,
        user_id: str = "default",
        limit: int = 3,
    ) -> list[MemoryEntry]:
        if limit <= 0 or not query or not query.strip():
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        user_entries = self.list_memories(user_id=user_id)
        scored: list[tuple[float, str, int, MemoryEntry]] = []

        for idx, entry in enumerate(user_entries):
            content_tokens = _tokenize(entry.content)
            tag_tokens = _tokenize(" ".join(entry.tags)) if entry.tags else set()
            content_hits = len(query_tokens & content_tokens)
            tag_hits = len(query_tokens & tag_tokens)
            score = float(content_hits) + 1.5 * float(tag_hits)
            if score > 0.0:
                scored.append((score, entry.created_at, idx, entry))

        # Higher score first; break ties by recency (newest timestamp, then latest insertion).
        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in scored[:limit]]

    @staticmethod
    def format_for_prompt(entries: list[MemoryEntry]) -> str:
        if not entries:
            return ""
        lines = [
            "<memory>",
            "以下是从跨会话长期记忆中召回的用户偏好与历史事实，仅供参考（若与当前轮次明确要求冲突，以当前轮次为准）：",
        ]
        for entry in entries:
            tag_suffix = f" [tags: {', '.join(entry.tags)}]" if entry.tags else ""
            lines.append(f"- {entry.content}{tag_suffix}")
        lines.append("</memory>")
        return "\n".join(lines)
