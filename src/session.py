"""Persistent per-session state storage with atomic JSON writes.

Design rationale:
- Each session is stored in an isolated JSON file keyed by a sanitized session_id,
  preventing path traversal and cross-session collisions.
- Writes go to a sibling temporary file followed by os.replace() so a crash or
  interrupted I/O never leaves a half-written, unparseable session JSON file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_session_id(session_id: str) -> str:
    """Sanitize session_id into a path-safe filename stem without collisions."""
    if _SAFE_ID_RE.match(session_id):
        return session_id
    # Replace unsafe chars (including path separators and '..') and append a short
    # SHA-1 suffix so distinct raw IDs like 'a/b' and 'a:b' never collide.
    digest = hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:10]
    cleaned = _UNSAFE_CHARS_RE.sub("_", session_id).strip("._-")[:48]
    prefix = cleaned or "session"
    return f"{prefix}_{digest}"


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    """Write JSON to a sibling temp file and atomically swap it into place.

    Using a temp file in the same directory plus os.replace() guarantees readers
    observe either the complete previous snapshot or the complete new snapshot,
    preventing half-written JSON corruption on crash or abrupt termination.
    """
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
class SessionData:
    """Serialized state for a single conversation session."""

    session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    todos: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "messages": list(self.messages),
            "summary": self.summary,
            "todos": list(self.todos),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionData":
        raw_messages = data.get("messages")
        messages = [m for m in raw_messages if isinstance(m, dict)] if isinstance(raw_messages, list) else []
        raw_todos = data.get("todos")
        todos = [t for t in raw_todos if isinstance(t, dict)] if isinstance(raw_todos, list) else []
        created_at = str(data.get("created_at") or _utc_now_iso())
        updated_at = str(data.get("updated_at") or created_at)
        return cls(
            session_id=str(data.get("session_id", "default")),
            messages=messages,
            summary=str(data.get("summary", "")),
            todos=todos,
            created_at=created_at,
            updated_at=updated_at,
        )


class SessionStore:
    """Filesystem-backed store for SessionData snapshots."""

    def __init__(self, sessions_dir: Path | str) -> None:
        self.sessions_dir = Path(sessions_dir)

    def _session_path(self, session_id: str) -> Path:
        safe_id = _safe_session_id(session_id)
        return self.sessions_dir / f"{safe_id}.json"

    def load(self, session_id: str) -> SessionData:
        path = self._session_path(session_id)
        if not path.is_file():
            return SessionData(session_id=session_id)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return SessionData(session_id=session_id)
        if not isinstance(raw, dict):
            return SessionData(session_id=session_id)
        if "session_id" not in raw or not raw["session_id"]:
            raw = {**raw, "session_id": session_id}
        return SessionData.from_dict(raw)

    def save(self, session: SessionData) -> None:
        session.updated_at = _utc_now_iso()
        _atomic_write_json(self._session_path(session.session_id), session.to_dict())

    def reset(self, session_id: str) -> SessionData:
        path = self._session_path(session_id)
        path.unlink(missing_ok=True)
        fresh = SessionData(session_id=session_id)
        self.save(fresh)
        return fresh

    def list_sessions(self) -> list[str]:
        if not self.sessions_dir.is_dir():
            return []
        session_ids: set[str] = set()
        for path in self.sessions_dir.glob("*.json"):
            if path.name.startswith(".") or path.name.endswith(".tmp"):
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            sid = raw.get("session_id")
            if isinstance(sid, str) and sid:
                session_ids.add(sid)
        return sorted(session_ids)
