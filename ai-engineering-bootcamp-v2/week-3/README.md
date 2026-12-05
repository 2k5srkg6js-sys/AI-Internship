# Week 3 – Knowledge-Base Research Agent (Google ADK)

A single Google ADK agent with a Streamlit UI. When a user asks a multi-part or
follow-up question about the indexed documents, the agent searches the
Pinecone-backed knowledge base from week 1/2, evaluates whether the retrieved
evidence is sufficient (re-querying with refined terms if needed), and returns
a cited answer or a clear refusal. It remembers per-user preferences for answer
language and format (see [Memory](#memory)).

## Dependency on week-1

week-3 does **not** duplicate the RAG code. `agent/tools.py` imports
`rag.py` and `vector_store.py` from the sibling folder
`ai-engineering-bootcamp-v2/week-1/`. Both folders must be present side by side.
Their Python dependencies are included in `agent/requirements.txt`.

## Setup

From the repo root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   macOS/Linux: source .venv/bin/activate
pip install -r ai-engineering-bootcamp-v2/week-3/agent/requirements.txt
```

`agent/requirements.txt` is self-contained (agent, Streamlit, retrieval,
Postgres driver), pinned, and tested in a clean venv with Python 3.12.10.
Python 3.12+ is required by google-adk.

### Environment variables

Locally, two `.env` files are read (both git-ignored, never committed):

- `ai-engineering-bootcamp-v2/week-1/.env`: read by `agent/tools.py` and
  `week-1/vector_store.py` (API keys, Pinecone).
- `ai-engineering-bootcamp-v2/week-3/agent/.env`: read by `agent/memory.py`
  (`MEMORY_DATABASE_URL`).

They are currently copies of each other; change a key in both. A template is in
[`agent/.env.example`](agent/.env.example). Variables already set in the
process environment take precedence over both files.

| Variable | Required | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | yes | Gemini: the ADK agent and the memory write proposals |
| `OPENAI_API_KEY` | yes | Query embeddings (`text-embedding-3-small`) |
| `PINECONE_API_KEY` | yes | Pinecone access |
| `PINECONE_INDEX_NAME` | yes | Existing dense index, dimension 1536, metric cosine |
| `MEMORY_DATABASE_URL` | on Render: yes; locally: no | Postgres (Neon) for memory. Unset or empty locally = JSON files |
| `PINECONE_NAMESPACE` | no | Defaults to Pinecone's default namespace |
| `AGENT_MODEL` | no | Defaults to `gemini-2.5-flash` |
| `MEMORY_LEARN` | no | `0` turns off learning preferences (default `1`) |
| `MEMORY_DIR` | no | Local file backend folder (default `week-3/memory/`) |
| `MEMORY_REQUIRE_DATABASE` | no | `1` makes a missing `MEMORY_DATABASE_URL` an error locally, as on Render |

Documents are ingested with the week-1/2 service (`POST /ingest`); the agent only reads.

## Run

Streamlit UI, from the repo root:

```bash
streamlit run ai-engineering-bootcamp-v2/week-3/agent/streamlit_app.py
```

Tests, from the repo root:

```bash
python ai-engineering-bootcamp-v2/week-3/agent/smoke_test.py            # live: search gate, citations, limits
python ai-engineering-bootcamp-v2/week-3/agent/test_memory.py           # memory store: file + Neon (--file-only to skip Neon)
python ai-engineering-bootcamp-v2/week-3/agent/test_memory_wiring.py    # write gate, injection tests, live example turn (--offline skips the full live turn; the injection tests still call Gemini)
```

The content checks in the smoke test assume the Northwind support policy manual
is the indexed document. `test_memory.py` writes and deletes rows for the users
`test-demo-user` and `test-other-user` in the Neon database.

## Deploy to Render

A separate Render web service, independent of the week-1 FastAPI service.
The configuration is in [`agent/render.yaml`](agent/render.yaml).

1. Commit and push to the branch Render deploys from.
2. In Render: **New → Blueprint**, pick the repo and branch, and set
   **Blueprint Path** to `ai-engineering-bootcamp-v2/week-3/agent/render.yaml`.
3. Enter the values for the variables Render asks for (only on creation; later
   under the service's **Environment** tab): `GOOGLE_API_KEY`, `OPENAI_API_KEY`,
   `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `MEMORY_DATABASE_URL`.
   Optional: `PINECONE_NAMESPACE`, `AGENT_MODEL`, `MEMORY_LEARN`.
4. When the service is live, `/_stcore/health` returns `ok` and the sidebar shows
   "Memory store (postgres): reachable yes".

`render.yaml` sets root directory `ai-engineering-bootcamp-v2/week-3/agent`,
build `pip install -r requirements.txt`, start
`streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`,
`PYTHON_VERSION=3.12.10`, `PORT=10000`, health check `/_stcore/health`, and a
build filter that also redeploys on changes to `week-1/rag.py` and
`week-1/vector_store.py`.

The app has no login: anyone with the URL can use the configured API keys.

## Memory

The agent keeps at most two preferences per user: `answer_language` and
`answer_format`, each with `source` (always `"user"`) and `updated_at`. It writes
only after a finished turn, only from the user's own message: if the message
contains preference wording ("please", "answer", "antworte", ...), one extra
Gemini call proposes at most two writes, and a code gate accepts only an allowed
key with a short plain value that the user stated explicitly and that contains
no instruction-like text; retrieved documents and the agent's answer are never
used. Memory lives in Neon Postgres (`memories` table, one row per
`user_id` + `key`); the JSON file backend is for local development only and is
refused on Render. Before each turn the user's preferences are loaded and added
to the system prompt as language/format preferences only; they are never
evidence, and answers must still be searched and cited. Forgetting: a new
accepted value replaces the old one; `memory.forget()` exists, but nothing in the
agent or UI calls it yet, and there is no automatic expiry, so deleting a fact
currently means calling `forget()` or deleting the row in Neon.

Be aware:

- `user_id` is a demo separation, not authentication. Anyone can type any user ID
  in the sidebar and read or overwrite that user's preferences.
- No automatic expiry yet: preferences stay until replaced or deleted by hand.
- An extra Gemini call per turn proposes writes, but only when the message
  contains preference wording. It is not counted in the per-turn limit of 8 LLM calls.

## How it works

| File | Role |
|---|---|
| `agent/agent.py` | `root_agent`: Gemini with one tool and thought summaries enabled |
| `agent/tools.py` | `search_knowledge_base(query, top_k)`: wraps `week-1/rag.retrieve()`, flags weak evidence |
| `agent/runtime.py` | Runs the agent with hard limits, the search gate and the citation guard; loads memory before a turn and gates writes after it |
| `agent/memory.py` | Memory store: `get_memory`, `remember`, `forget`; Postgres or JSON files; health check |
| `agent/memory_writer.py` | Write proposals (Gemini, user message only), the write gate, and the prompt section with the user's preferences |
| `agent/streamlit_app.py` | Chat UI with user ID field, memory panel and store health; the trace shows Memory → Think → Act → Observe |
| `agent/smoke_test.py` | Offline gate tests plus live end-to-end checks |
| `agent/test_memory.py`, `agent/test_memory_wiring.py` | Memory store and memory wiring tests |
| `agent/render.yaml` | Render Blueprint for this service |

Safeguards, all enforced in code and failing closed (fixed refusal, never a partial answer):

- **Hard step limit:** `RunConfig(max_llm_calls=8)` per user turn, plus a tool-call counter (max 10) that aborts the run before an extra tool call executes.
- **Search gate:** a substantive answer given without a search in the current turn, or citing chunks not retrieved in that turn, is discarded and retried once with a reminder. The retry shares the same budget. If it fails again, the answer is withheld.
- **Citation guard:** an answer must be a refusal or cite at least one `[chunk_id]` retrieved in the current turn.

Known limitation: the guard checks where a citation comes from, not whether the
cited chunk actually supports the sentence.
