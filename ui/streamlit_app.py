"""Streamlit front-end.  Run with:  streamlit run ui/streamlit_app.py"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from agents.schema_agent import discover_schema, render_schema  # noqa: E402
from database.seed import seed_database  # noqa: E402
from llm.factory import get_llm_provider  # noqa: E402
from services.query_service import QueryRequest, QueryResponse, process_query  # noqa: E402

EXAMPLES = [
    "How many employees are in each department?",
    "Total revenue by product category",
    "What is the monthly revenue for 2024?",
    "List the top 5 customers by number of orders.",
    "Which products have never been ordered?",
    "Show me the numbers",
]
STATUS_COLOR = {"completed": "green", "failed": "red", "clarification_needed": "orange"}

st.set_page_config(page_title="Agentic SQL", layout="wide")


@st.cache_resource
def _init() -> str:
    seed_database()
    return get_llm_provider().name()


provider_name = _init()
st.session_state.setdefault("history", [])
st.session_state.setdefault("session_id", str(uuid.uuid4()))
st.session_state.setdefault("question", "")

with st.sidebar:
    st.header("Agentic SQL")
    st.caption(f"LLM provider: **{provider_name}**")
    st.caption(f"Session: `{st.session_state.session_id[:8]}`")
    if st.button("New session", width="stretch"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()
    st.subheader("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, key=f"ex-{ex}", width="stretch"):
            st.session_state.question = ex
    with st.expander("Database schema"):
        schema, _ = discover_schema()
        st.code(render_schema(schema), language="sql")

st.title("Ask your database")
question = st.text_area("Question", key="question", height=80,
                        placeholder="e.g. What are the top 5 customers by total order amount?")
if st.button("Run", type="primary") and question.strip():
    with st.spinner("Agent working: intent → schema → plan → SQL → validate → execute → verify"):
        response = process_query(QueryRequest(question=question.strip(),
                                              session_id=st.session_state.session_id))
    st.session_state.history.insert(0, (question.strip(), response))


def _chart(df: pd.DataFrame) -> None:
    """Bar/line chart when the result is one label column + one numeric column."""
    if len(df.columns) != 2 or len(df) < 2:
        return
    label, value = df.columns
    if not pd.api.types.is_numeric_dtype(df[value]):
        return
    data = df.set_index(label)[value]
    if "month" in label.lower() or "date" in label.lower():
        st.line_chart(data)
    else:
        st.bar_chart(data)


def _render(q: str, r: QueryResponse, expanded: bool) -> None:
    with st.expander(f"**{q}**", expanded=expanded):
        color = STATUS_COLOR.get(r.status, "gray")
        conf = f" · confidence {r.confidence:.2f}" if r.confidence is not None else ""
        st.markdown(f":{color}[{r.status}] · {r.attempts} attempt(s) · "
                    f"{r.llm_usage.get('llm_calls', 0)} LLM calls · "
                    f"{r.llm_usage.get('total_tokens', 0)} tokens · {r.duration_ms:.0f} ms{conf}")
        if r.answer:
            st.markdown(f"**Answer:** {r.answer}")
        for c in r.caveats:
            st.caption(f"⚠ {c}")
        if r.sql:
            st.code(r.sql, language="sql")
        if r.results:
            df = pd.DataFrame(r.results, columns=r.columns or None)
            tab_table, tab_chart = st.tabs(["Table", "Chart"])
            with tab_table:
                st.dataframe(df, width="stretch", hide_index=True)
            with tab_chart:
                _chart(df)
        if r.corrections:
            st.markdown("**Self-correction**")
            for c in r.corrections:
                st.info(f"{c['details']}\n\nbefore: `{c['original_sql']}`\n\n"
                        f"after: `{c['corrected_sql']}`")
        if r.trace:
            with st.popover("Execution trace"):
                st.dataframe(pd.DataFrame([
                    {"attempt": t["attempt"], "step": t["step"], "ok": t["success"],
                     "ms": t["duration_ms"], "error": t["error"]} for t in r.trace
                ]), hide_index=True)


for i, (q, r) in enumerate(st.session_state.history[:20]):
    _render(q, r, expanded=i == 0)
