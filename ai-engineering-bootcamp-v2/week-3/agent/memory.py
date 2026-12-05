"""Durable per-user memory for the research agent (not wired into the agent yet).

Based on JsonMemoryStore from ai-engineering-bootcamp/agentic-memory/memory_helpers.py,
but keyed by user_id, with source + updated_at on every fact and two backends:

- MEMORY_DATABASE_URL unset or empty -> one JSON file per user: <MEMORY_DIR>/<user_id>.json
  (MEMORY_DIR defaults to week-3/memory/, git-ignored). Writes are atomic.
- MEMORY_DATABASE_URL set            -> Postgres (e.g. Neon), table `memories`.

Interface:
    get_memory(user_id)                      -> {key: {"value", "source", "updated_at"}}
    remember(user_id, key, value, source)    -> None
    forget(user_id, key)                     -> True if a fact was deleted

Memory holds preferences about HOW to answer, never facts about the documents:
answers must still come from search_knowledge_base with citations.

The database URL is read from the environment (week-3/agent/.env is loaded, existing
variables win). It is never printed or logged; error messages are redacted.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv

# ai-engineering-bootcamp-v2/week-3/agent/memory.py
_AGENT_DIR = Path(__file__).resolve().parent
_WEEK3_DIR = _AGENT_DIR.parent
# week-3/agent/.env (git-ignored). override=False: a variable already set in the
# process (also set to "") wins, so MEMORY_DATABASE_URL= forces the file backend.
load_dotenv(_AGENT_DIR / ".env", override=False)

# Facts v1: only these keys, only stated by the user themselves.
ALLOWED_KEYS = frozenset({"answer_language", "answer_format"})
ALLOWED_SOURCES = frozenset({"user"})
MAX_VALUE_LEN = 200

_USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS memories (
    user_id    TEXT        NOT NULL,
    key        TEXT        NOT NULL,
    value      TEXT        NOT NULL,
    source     TEXT        NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (user_id, key)
)
"""
_table_ready = False  # CREATE TABLE runs once per process


class MemoryStoreError(RuntimeError):
    """Storage failed. The message never contains the database URL."""


# ---------------------------------------------------------------- public API
def get_memory(user_id: str) -> dict[str, dict[str, str]]:
    uid = _check_user_id(user_id)
    _require_backend()
    return _pg_get(uid) if _db_url() else _file_get(uid)


def remember(user_id: str, key: str, value: str, source: str = "user") -> None:
    uid = _check_user_id(user_id)
    if key not in ALLOWED_KEYS:
        raise ValueError(f"Unknown memory key {key!r}; allowed: {sorted(ALLOWED_KEYS)}")
    if source not in ALLOWED_SOURCES:
        raise ValueError(f"Source {source!r} not allowed; allowed: {sorted(ALLOWED_SOURCES)}")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("value must be a non-empty string")
    value = value.strip()
    if len(value) > MAX_VALUE_LEN:
        raise ValueError(f"value longer than {MAX_VALUE_LEN} characters")
    _require_backend()
    now = datetime.now(timezone.utc)
    if _db_url():
        _pg_remember(uid, key, value, source, now)
    else:
        _file_remember(uid, key, value, source, now)


def forget(user_id: str, key: str) -> bool:
    uid = _check_user_id(user_id)
    _require_backend()
    return _pg_forget(uid, key) if _db_url() else _file_forget(uid, key)


def is_production() -> bool:
    """On Render (RENDER=true is set in every service) or when forced via MEMORY_REQUIRE_DATABASE=1."""

    return (os.getenv("RENDER", "").strip().lower() == "true"
            or os.getenv("MEMORY_REQUIRE_DATABASE", "").strip() == "1")


def config_error() -> str | None:
    """A message if the store is misconfigured, else None. Never contains the URL."""

    if is_production() and not _db_url():
        return ("MEMORY_DATABASE_URL is not set. In production memory must use Postgres; "
                "the file fallback is disabled (files on Render are lost on every deploy). "
                "Set it in the Render dashboard under Environment.")
    return None


def health() -> tuple[bool, str]:
    """(reachable, short detail) for the UI. Runs SELECT 1 or checks the folder. No URL in the detail."""

    err = config_error()
    if err:
        return False, "not configured"
    if _db_url():
        try:
            _pg_run("SELECT 1", (), fetch=True)
            return True, "postgres reachable"
        except MemoryStoreError as exc:
            return False, str(exc)
    try:
        folder = _memory_dir()
        folder.mkdir(parents=True, exist_ok=True)
        return os.access(folder, os.W_OK), "file folder writable"
    except OSError as exc:
        return False, f"file folder not usable ({type(exc).__name__})"


def validate_user_id(user_id: str) -> str:
    """Public check for callers (UI, AgentSession). Raises ValueError if not allowed."""

    return _check_user_id(user_id)


def backend_name() -> str:
    """'postgres', 'file' or 'missing', for tests and the UI. Never returns the URL."""

    if config_error():
        return "missing"
    return "postgres" if _db_url() else "file"


# ------------------------------------------------------------------- helpers
def _db_url() -> str:
    return (os.getenv("MEMORY_DATABASE_URL") or "").strip()


def _require_backend() -> None:
    """Fail closed in production instead of silently writing to local files."""

    err = config_error()
    if err:
        raise MemoryStoreError(err)


def _check_user_id(user_id: str) -> str:
    """Reject (not strip) anything but letters, digits, - and _.

    Rejecting avoids two different ids collapsing into one file, and makes
    '../x', 'a/b' or 'C:' impossible as file names.
    """

    if not isinstance(user_id, str) or not _USER_ID_RE.fullmatch(user_id):
        raise ValueError("user_id must be 1-64 characters: letters, digits, '-' or '_'")
    return user_id


# -------------------------------------------------------------- file backend
def _memory_dir() -> Path:
    return Path(os.getenv("MEMORY_DIR") or (_WEEK3_DIR / "memory"))


def _user_file(uid: str) -> Path:
    return _memory_dir() / f"{uid}.json"


def _file_read(uid: str) -> dict[str, Any]:
    path = _user_file(uid)
    if not path.exists():
        return {"user_id": uid, "facts": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _file_write(uid: str, data: dict[str, Any]) -> None:
    """Atomic: write a temp file in the same folder, then os.replace() it.

    A crash leaves either the old or the new file, never a half-written one.
    """

    folder = _memory_dir()
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{uid}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, _user_file(uid))
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _file_get(uid: str) -> dict[str, dict[str, str]]:
    return {k: dict(v) for k, v in _file_read(uid).get("facts", {}).items()}


def _file_remember(uid: str, key: str, value: str, source: str, now: datetime) -> None:
    data = _file_read(uid)
    data.setdefault("facts", {})[key] = {
        "value": value, "source": source, "updated_at": now.isoformat(),
    }
    _file_write(uid, data)


def _file_forget(uid: str, key: str) -> bool:
    data = _file_read(uid)
    if key not in data.get("facts", {}):
        return False
    del data["facts"][key]
    _file_write(uid, data)
    return True


# ---------------------------------------------------------- postgres backend
def _redact(text: str) -> str:
    url = _db_url()
    secrets = [url]
    try:
        parts = urlsplit(url)
        secrets += [parts.password or "", parts.netloc]
    except ValueError:
        pass
    for s in secrets:
        if s:
            text = text.replace(s, "<redacted>")
    return text


def _pg_run(sql: str, params: tuple, fetch: bool = False) -> Any:
    """One short connection per call (fits Neon's serverless endpoint)."""

    global _table_ready
    try:
        import psycopg
    except ImportError as exc:
        raise MemoryStoreError("MEMORY_DATABASE_URL is set but psycopg is not installed "
                               "(pip install -r week-3/agent/requirements.txt).") from exc
    try:
        with psycopg.connect(_db_url(), connect_timeout=10) as conn:
            if not _table_ready:
                conn.execute(_CREATE_TABLE)
                _table_ready = True
            cur = conn.execute(sql, params)  # parameterised: values never go into the SQL text
            return cur.fetchall() if fetch else cur.rowcount
    except psycopg.Error as exc:
        # `from None` drops the original exception, whose text could contain connection details.
        raise MemoryStoreError(_redact(f"Postgres error ({type(exc).__name__}): {exc}")[:300]) from None


def _pg_get(uid: str) -> dict[str, dict[str, str]]:
    rows = _pg_run(
        "SELECT key, value, source, updated_at FROM memories WHERE user_id = %s ORDER BY key",
        (uid,), fetch=True,
    )
    return {k: {"value": v, "source": s, "updated_at": ts.astimezone(timezone.utc).isoformat()}
            for k, v, s, ts in rows}


def _pg_remember(uid: str, key: str, value: str, source: str, now: datetime) -> None:
    _pg_run(
        """
        INSERT INTO memories (user_id, key, value, source, updated_at)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (user_id, key)
        DO UPDATE SET value = EXCLUDED.value, source = EXCLUDED.source,
                      updated_at = EXCLUDED.updated_at
        """,
        (uid, key, value, source, now),
    )


def _pg_forget(uid: str, key: str) -> bool:
    return _pg_run("DELETE FROM memories WHERE user_id = %s AND key = %s", (uid, key)) > 0
