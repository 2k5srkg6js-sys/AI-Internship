# week-3/agent – rules that must never be lost

ADK research agent (Gemini 2.5 Flash, Streamlit UI) over the week-1 Pinecone
index, with per-user memory. These rules apply to every change in this folder.

## Memory

1. **Memory lives in Neon Postgres.** `MEMORY_DATABASE_URL` selects the Postgres
   backend. The JSON file backend (`week-3/memory/<user_id>.json`) is for local
   development only. On Render (`RENDER=true`) or with `MEMORY_REQUIRE_DATABASE=1`,
   a missing URL must raise `MemoryStoreError` and show an error in the sidebar.
   Never add a silent fallback to files: Render's disk is wiped on every deploy.
2. **Every write goes through the write gate and the store's validation.**
   Path: `memory_writer.propose()` → `memory_writer.gate()` → `memory.remember()`.
   No other code may call `remember()` with model output. Do not loosen the gate
   (key allowlist, short plain value, verbatim quote from the user's message,
   preference wording, instruction-like text blocked) without adding a test in
   `test_memory_wiring.py` first. The extractor only ever gets the user's
   message: never retrieved chunks, never the model's answer.
3. **Every row is keyed by `user_id`.** Primary key `(user_id, key)`. Every read,
   write and delete filters by `user_id`. `user_id` must pass
   `memory.validate_user_id()` (letters, digits, `-`, `_`, max 64), which is
   rejected, not stripped. SQL uses placeholders only (`%s`), never string formatting.
4. **Memory is for language/format preferences only, never evidence.** Allowed
   keys: `answer_language`, `answer_format`; allowed source: `"user"`. Never store
   document facts, answers, chunk_ids, names or other personal/customer data.
   Answers stay grounded in `search_knowledge_base` results with citations; the
   search gate and citation guard in `runtime.py` must not depend on memory.

## Secrets

5. **Secrets stay in environment variables, never in git or screenshots.**
   - Local: `week-3/agent/.env` (memory) and `week-1/.env` (agent, retrieval),
     both git-ignored. Render: the service's Environment settings.
   - Never print, log, display or commit a key or `MEMORY_DATABASE_URL`. The UI
     shows only variable names, reachable yes/no and redacted error messages;
     keep it that way.
   - Error messages from the store are redacted (`memory._redact`,
     `runtime._redact`); new error paths must redact too.
   - Before a commit, check that no `.env` is staged and scan the diff for keys.
   - Screenshots of the app, terminal or Render dashboard must not show `.env`
     contents, the Environment tab values or the Neon connection string.

## Scope

- Do not touch `week-1/agent/` (untracked copy) or the week-1 Render service.
- The week-3 Render service is configured by `render.yaml` in this folder
  (Blueprint path `ai-engineering-bootcamp-v2/week-3/agent/render.yaml`). Do not
  add a `render.yaml` or `.python-version` at the repo root: both would affect week-1.

## Checks before reporting a change as done

```bash
python ai-engineering-bootcamp-v2/week-3/agent/test_memory.py           # file + Neon
python ai-engineering-bootcamp-v2/week-3/agent/test_memory_wiring.py    # gate, injections, live turn
python ai-engineering-bootcamp-v2/week-3/agent/smoke_test.py            # search gate, citations
```
