"""Tests for agent/memory.py against the file backend AND Postgres (Neon).

Run from the repo root (any working directory works):
    python ai-engineering-bootcamp-v2/week-3/agent/test_memory.py
    python ai-engineering-bootcamp-v2/week-3/agent/test_memory.py --file-only

Every step runs in a NEW Python process, so "write, restart, read" is a real restart.

Cases per backend:
  1. durability: write a fact, new process, read it back (value, source, updated_at)
  2. isolation:  test-demo-user and test-other-user never see each other's facts
  +  forget:     a deleted fact is gone after a restart
Offline (file backend): user_id sanitising, key allowlist, source allowlist, atomic write.

The Neon run needs MEMORY_DATABASE_URL in week-3/agent/.env. It writes rows for
test-demo-user / test-other-user and deletes them again at the end.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent
USERS = ("test-demo-user", "test-other-user")  # never the app default "demo-user"
KEYS = ("answer_language", "answer_format")

failures: list[str] = []


def check(cond: bool, label: str) -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
    if not cond:
        failures.append(label)


# ------------------------------------------------------------ child process
def child_main(argv: list[str]) -> None:
    """Runs inside a fresh process: one memory operation, JSON on stdout."""

    sys.path.insert(0, str(AGENT_DIR))
    import memory  # noqa: E402  (imported directly: no ADK/Pinecone needed)

    op, uid, *rest = argv
    if op == "remember":
        memory.remember(uid, rest[0], rest[1], source="user")
        out: object = "ok"
    elif op == "get":
        out = memory.get_memory(uid)
    elif op == "forget":
        out = memory.forget(uid, rest[0])
    else:
        raise SystemExit(f"unknown op {op}")
    print(json.dumps({"backend": memory.backend_name(), "result": out}))


class Backend:
    def __init__(self, name: str, env: dict[str, str]) -> None:
        self.name = name
        self.env = env
        self.outputs: list[str] = []  # everything the children printed, checked for leaks

    def run(self, *args: str) -> object:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", *args],
            env=self.env, capture_output=True, text=True, timeout=60,
        )
        self.outputs.append(proc.stdout + proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"child {args} failed:\n{proc.stderr.strip()[-800:]}")
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["backend"] == self.name, f"expected {self.name}, got {payload['backend']}"
        return payload["result"]

    def cleanup(self) -> None:
        for uid in USERS:
            for key in KEYS:
                self.run("forget", uid, key)


def is_iso(ts: object) -> bool:
    try:
        return datetime.fromisoformat(str(ts)).tzinfo is not None
    except ValueError:
        return False


# ------------------------------------------------------------------- cases
def run_backend_cases(b: Backend) -> None:
    print(f"\n=== backend: {b.name} ===")
    b.cleanup()

    # 1. durability across a restart
    b.run("remember", "test-demo-user", "answer_language", "German")      # process 1 writes
    b.run("remember", "test-demo-user", "answer_format", "short bullets")  # process 2 writes
    facts = b.run("get", "test-demo-user")                                  # process 3 reads
    check(facts.get("answer_language", {}).get("value") == "German",
          "1. fact written in one process is read back in a new process")
    check(facts.get("answer_format", {}).get("value") == "short bullets",
          "1. second fact survives the restart too")
    check(all(f.get("source") == "user" for f in facts.values()), "1. every fact has source='user'")
    check(all(is_iso(f.get("updated_at")) for f in facts.values()),
          "1. every fact has a timezone-aware updated_at")

    # overwrite = same key, new value (upsert), still one row
    b.run("remember", "test-demo-user", "answer_language", "English")
    facts = b.run("get", "test-demo-user")
    check(facts["answer_language"]["value"] == "English" and len(facts) == 2,
          "1. remember() on an existing key overwrites it")
    b.run("remember", "test-demo-user", "answer_language", "German")

    # 2. isolation
    check(b.run("get", "test-other-user") == {}, "2. test-other-user starts empty while test-demo-user has facts")
    b.run("remember", "test-other-user", "answer_language", "French")
    other = b.run("get", "test-other-user")
    demo = b.run("get", "test-demo-user")
    check(other.get("answer_language", {}).get("value") == "French" and "answer_format" not in other,
          "2. test-other-user sees only its own fact")
    check(demo["answer_language"]["value"] == "German",
          "2. writing for test-other-user did not change test-demo-user")
    b.run("forget", "test-other-user", "answer_language")
    check(b.run("get", "test-demo-user")["answer_language"]["value"] == "German",
          "2. forget() for test-other-user did not touch test-demo-user")

    # forget
    check(b.run("forget", "test-demo-user", "answer_format") is True, "forget() returns True when a fact existed")
    check("answer_format" not in b.run("get", "test-demo-user"), "forgotten fact is gone after a restart")
    check(b.run("forget", "test-demo-user", "answer_format") is False, "forget() returns False when nothing to delete")

    b.cleanup()
    check(all(b.run("get", u) == {} for u in USERS), "cleanup: test users are empty again")


def run_offline_cases(memory_dir: Path) -> None:
    print("\n=== offline: validation (file backend) ===")
    os.environ["MEMORY_DATABASE_URL"] = ""
    os.environ["MEMORY_DIR"] = str(memory_dir)
    sys.path.insert(0, str(AGENT_DIR))
    import memory

    for bad in ("../x", "..\\x", "a/b", "C:evil", "a b", "", "x" * 65, "user.json", "ü"):
        try:
            memory.get_memory(bad)
            check(False, f"user_id {bad!r} rejected")
        except ValueError:
            check(True, f"user_id {bad!r} rejected")

    for kwargs, label in (
        ({"key": "favourite_color", "value": "x", "source": "user"}, "unknown key rejected"),
        ({"key": "answer_language", "value": "x", "source": "agent"}, "source other than 'user' rejected"),
        ({"key": "answer_language", "value": "   ", "source": "user"}, "empty value rejected"),
        ({"key": "answer_language", "value": "x" * 201, "source": "user"}, "over-long value rejected"),
    ):
        try:
            memory.remember("test-demo-user", **kwargs)
            check(False, label)
        except ValueError:
            check(True, label)

    memory.remember("test-demo-user", "answer_language", "German")
    files = sorted(p.name for p in memory_dir.iterdir())
    check(files == ["test-demo-user.json"], f"atomic write leaves exactly one file, no temp files ({files})")
    memory.forget("test-demo-user", "answer_language")


def main() -> int:
    file_only = "--file-only" in sys.argv
    sys.path.insert(0, str(AGENT_DIR))
    import memory  # loads week-3/agent/.env into this process

    db_url = memory._db_url()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        offline_dir = tmp_path / "offline"
        offline_dir.mkdir()
        file_env = {**os.environ, "MEMORY_DATABASE_URL": "", "MEMORY_DIR": str(tmp_path / "files")}
        run_backend_cases(Backend("file", file_env))
        run_offline_cases(offline_dir)

    if file_only:
        print("\n(postgres skipped: --file-only)")
    elif not db_url:
        check(False, "MEMORY_DATABASE_URL is set (needed for the Neon run; use --file-only to skip)")
    else:
        pg_env = {**os.environ, "MEMORY_DATABASE_URL": db_url}
        pg = Backend("postgres", pg_env)
        try:
            run_backend_cases(pg)
        finally:
            leaked = any(db_url in out for out in pg.outputs)
            check(not leaked, "database URL never appears in any output")

    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child_main(sys.argv[2:])
    else:
        sys.exit(main())
