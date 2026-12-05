"""Session 3 UI: chat with the ADK knowledge-base agent and see its Think -> Act -> Observe loop.

Run from the repo root:
    streamlit run ai-engineering-bootcamp-v2/week-3/agent/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# week-3/ first, so `agent` resolves to the package and not to agent/agent.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from agent import memory  # noqa: E402
from agent.agent import MODEL  # noqa: E402
from agent.runtime import (  # noqa: E402
    DEFAULT_USER_ID, MAX_LLM_CALLS, MAX_TOOL_CALLS, AgentResult, AgentSession,
)

EXAMPLES = [
    "Until when can I return a holiday purchase, and who must approve a $600 refund?",
    "What are the rules for duplicate charges and price-match requests?",
    "What was Northwind's total revenue in 2025?",
]

STATUS_LABEL = {
    "ok": ("success", "Answered with verified citations"),
    "refused": ("info", "Refused: not covered by the indexed documents"),
    "limit_llm": ("warning", f"Fail-closed: LLM-call limit ({MAX_LLM_CALLS}) reached"),
    "limit_tools": ("warning", f"Fail-closed: tool-call limit ({MAX_TOOL_CALLS}) reached"),
    "uncited": ("warning", "Fail-closed: answer had no citations"),
    "invalid_citation": ("warning", "Fail-closed: answer cited chunks that were never retrieved"),
    "no_search": ("warning", "Fail-closed: agent answered without searching, even after retry"),
    "timeout": ("warning", "Fail-closed: turn timed out"),
    "error": ("error", "Fail-closed: internal error"),
}


def render_trace(trace: list[dict]) -> None:
    """Show the run as numbered Think -> Act -> Observe cycles."""

    if not trace:
        st.caption("No steps recorded.")
        return
    cycle, prev = 0, None
    for step in trace:
        kind = step["kind"]
        if kind == "memory":
            decision = (step.get("write") or {}).get("decision")
            box = {"accepted": st.success, "rejected": st.warning}.get(decision, st.info)
            box(f"🗂️ **Memory** — {step['text']}")
            continue
        # A new cycle starts with the first Think/Act, or after an Observe.
        if kind in ("think", "act") and (prev is None or prev == "observe"):
            cycle += 1
            st.markdown(f"**Cycle {cycle}**")
        if kind == "think":
            st.info(f"🧠 **Think** — {step['text']}")
        elif kind == "act":
            args = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
            st.warning(f"🔧 **Act** — `{step['tool']}({args})`")
        elif kind == "observe":
            if step.get("status") != "ok":
                st.error(f"👀 **Observe** — tool error: {step.get('error')}")
            else:
                lines = [f"- `{h['chunk_id']}` · score {h['score']} · {h['preview']}…" for h in step["hits"]]
                st.success(f"👀 **Observe** — {len(step['hits'])} chunks\n\n" + "\n".join(lines))
        elif kind == "answer":
            st.markdown("✅ **Answer drafted** (checked by citation guard)")
        elif kind == "guard":
            st.error(f"⛔ **Guard** — {step['text']}")
        prev = kind


def render_result(r: AgentResult) -> None:
    level, label = STATUS_LABEL.get(r.status, ("error", r.status))
    st.markdown(r.answer)
    getattr(st, level)(label, icon=None)
    retry = " · search gate forced a retry" if r.retried else ""
    st.caption(f"tool calls: {r.tool_calls} · model responses: {r.llm_calls} · "
               f"cited: {len(r.cited_ids)}{retry}")
    if r.memory_writes:
        accepted = sum(d["decision"] == "accepted" for d in r.memory_writes)
        st.caption(f"memory: {accepted} saved · {len(r.memory_writes) - accepted} rejected")
    with st.expander("Agent trace: Memory → Think → Act → Observe", expanded=False):
        render_trace(r.trace)


st.set_page_config(page_title="KB Research Agent", page_icon="🔎", layout="centered")
st.title("Knowledge-Base Research Agent")
st.caption("Google ADK agent over the Session 2 Pinecone index: multi-part and follow-up questions, "
           "re-queries when evidence is thin, cited answer or clear refusal.")

@st.cache_data(ttl=30, show_spinner=False)
def memory_health() -> tuple[bool, str]:
    """SELECT 1 at most every 30 s for all viewers, not on every rerun. Never contains the URL."""

    return memory.health()


def reset_chat() -> None:
    """New user or 'New conversation': fresh chat, fresh ADK session id."""

    st.session_state.agent_session = None  # created below once the user_id is valid
    st.session_state.messages = []  # (role, payload)
    st.session_state.memory_log = []  # gate decisions of this chat


if "messages" not in st.session_state:
    reset_chat()

with st.sidebar:
    st.header("User")
    user_id = st.text_input(
        "User ID", value=DEFAULT_USER_ID, key="user_id", max_chars=64, on_change=reset_chat,
        help="Letters, digits, - and _ only. Changing it starts a new chat; "
             "preferences are stored per user ID.",
    )
    user_error = None
    try:
        memory.validate_user_id(user_id or "")
    except ValueError as exc:
        user_error = str(exc)
        st.error(user_error)

    # Memory store: config error first (production without Postgres), then reachability.
    store_error = memory.config_error()
    if store_error:
        st.error(store_error, title="Memory store not configured")
    else:
        reachable, detail = memory_health()
        label = f"Memory store ({memory.backend_name()}): reachable {'yes' if reachable else 'no'}"
        (st.success if reachable else st.error)(label if reachable else f"{label} — {detail}")

    with st.expander("Memory", icon=":material/psychology:"):
        st.caption(f"Backend: {memory.backend_name()} · keys: answer_language, answer_format")
        if user_error is None:
            try:
                facts = memory.get_memory(user_id)
            except Exception as exc:  # message is redacted by memory.py
                facts = {}
                st.warning(f"Memory unavailable: {exc}")
            if facts:
                st.table([{"key": k, "value": v["value"], "source": v["source"],
                           "updated": v["updated_at"][:19].replace("T", " ")}
                          for k, v in sorted(facts.items())])
            else:
                st.caption("No preferences stored for this user.")
        st.markdown("**Write log (this chat)**")
        if st.session_state.memory_log:
            st.dataframe(st.session_state.memory_log, hide_index=True)
        else:
            st.caption("No writes proposed yet.")

    st.header("Status")
    for var in ("GOOGLE_API_KEY", "OPENAI_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX_NAME"):
        (st.success if (os.getenv(var) or "").strip() else st.error)(var)
    st.markdown("---")
    st.markdown(f"**Model:** `{MODEL}`")
    st.markdown(f"**Hard limits per turn:** {MAX_LLM_CALLS} LLM calls · {MAX_TOOL_CALLS} tool calls")
    if st.button("New conversation", width="stretch"):
        reset_chat()
        st.rerun()
    st.markdown("---")
    st.markdown("**Examples**")
    example = None
    for ex in EXAMPLES:
        if st.button(ex, width="stretch"):
            example = ex

if user_error is not None:
    st.info("Enter a valid user ID in the sidebar to start chatting.")
    st.stop()
if st.session_state.agent_session is None:
    st.session_state.agent_session = AgentSession(user_id=user_id)

for role, payload in st.session_state.messages:
    with st.chat_message(role):
        render_result(payload) if role == "assistant" else st.markdown(payload)

prompt = st.chat_input("Ask about your indexed documents…") or example
if prompt:
    st.session_state.messages.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching and checking evidence…"):
            result = st.session_state.agent_session.ask(prompt)
        st.session_state.messages.append(("assistant", result))
        turn = sum(role == "user" for role, _ in st.session_state.messages)
        st.session_state.memory_log.extend(
            {"turn": turn, "key": d["key"], "value": d["value"], "decision": d["decision"],
             "reason": d["reason"], "gate": d["gate"]}
            for d in result.memory_writes
        )
        render_result(result)
        if result.memory_writes:
            st.rerun()  # refresh the sidebar memory table and write log
