from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from rag_lit.config import Settings, get_settings


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class SessionTurn(BaseModel):
    timestamp: str
    question: str
    queries: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    answer: str


class SessionRecord(BaseModel):
    session_id: str
    created_at: str
    updated_at: str
    turns: list[SessionTurn] = Field(default_factory=list)


def validate_session_id(session_id: str) -> str:
    if not SESSION_ID_PATTERN.fullmatch(session_id):
        raise ValueError(
            "Invalid session_id. Use 1-64 letters, numbers, underscores, or "
            "hyphens; the first character must be alphanumeric."
        )
    return session_id


class LocalSessionStore:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.settings.sessions_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        safe_id = validate_session_id(session_id)
        return self.settings.sessions_dir / f"{safe_id}.json"

    def load(self, session_id: str) -> SessionRecord:
        path = self._path(session_id)
        if not path.exists():
            now = datetime.now(timezone.utc).isoformat()
            return SessionRecord(
                session_id=session_id,
                created_at=now,
                updated_at=now,
            )
        try:
            return SessionRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            raise RuntimeError(f"Session file is corrupted: {path}. Error: {exc}") from exc

    def recent_history(self, session_id: str, limit: int = 3) -> list[SessionTurn]:
        if limit <= 0:
            return []
        return self.load(session_id).turns[-limit:]

    def append_turn(
        self,
        session_id: str,
        *,
        question: str,
        queries: list[str],
        chunk_ids: list[str],
        answer: str,
    ) -> SessionRecord:
        record = self.load(session_id)
        now = datetime.now(timezone.utc).isoformat()
        record.turns.append(
            SessionTurn(
                timestamp=now,
                question=question,
                queries=queries,
                chunk_ids=chunk_ids,
                answer=answer,
            )
        )
        record.updated_at = now
        path = self._path(session_id)
        path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return record


def format_recent_history(turns: list[SessionTurn]) -> str:
    if not turns:
        return "(none)"
    return "\n\n".join(
        f"User: {turn.question}\nAssistant: {turn.answer}"
        for turn in turns
    )

