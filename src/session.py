"""Persistent per-session JSON storage with path-safe IDs and atomic writes."""
from __future__ import annotations

import hashlib, json, os, re, uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def _safe_id(session_id: str) -> str:
    if _SAFE_ID_RE.match(session_id):
        return session_id
    digest = hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:10]
    return f"{_UNSAFE_RE.sub('_', session_id).strip('._-')[:48] or 'session'}_{digest}"

@dataclass(slots=True)
class SessionData:
    session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    todos: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionData:
        msgs = [m for m in data["messages"] if isinstance(m, dict)] if isinstance(data.get("messages"), list) else []
        todos = [t for t in data["todos"] if isinstance(t, dict)] if isinstance(data.get("todos"), list) else []
        created = str(data.get("created_at") or _utc_now())
        summary = "" if data.get("summary") is None else str(data["summary"])
        return cls(str(data.get("session_id") or "default"), msgs, summary, todos, created, str(data.get("updated_at") or created))

class SessionStore:
    def __init__(self, sessions_dir: Path | str) -> None:
        self.sessions_dir = Path(sessions_dir)
    def _path(self, session_id: str) -> Path:
        return self.sessions_dir / f"{_safe_id(session_id)}.json"
    @staticmethod
    def _quarantine_corrupt(path: Path) -> None:
        if path.is_file():
            try:
                os.replace(path, path.with_name(f"{path.name}.corrupt"))
            except OSError:
                pass
    def load(self, session_id: str) -> SessionData:
        path = self._path(session_id)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, IsADirectoryError):
            return SessionData(session_id=session_id)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            self._quarantine_corrupt(path)
            return SessionData(session_id=session_id)
        if not isinstance(raw, dict):
            self._quarantine_corrupt(path)
            return SessionData(session_id=session_id)
        return SessionData.from_dict({**raw, "session_id": raw.get("session_id") or session_id})
    def save(self, session: SessionData) -> None:
        session.updated_at = _utc_now()
        target = self._path(session.session_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(session.to_dict(), fh, ensure_ascii=False, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    def reset(self, session_id: str) -> SessionData:
        self._path(session_id).unlink(missing_ok=True)
        fresh = SessionData(session_id=session_id)
        self.save(fresh)
        return fresh
    def list_sessions(self) -> list[str]:
        if not self.sessions_dir.is_dir():
            return []
        ids: set[str] = set()
        for p in (p for p in self.sessions_dir.glob("*.json") if not p.name.startswith(".")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(raw, dict) and isinstance(raw.get("session_id"), str) and raw["session_id"]:
                ids.add(raw["session_id"])
        return sorted(ids)
