"""
Streamlit UI - Chat with your Table (RAG over structured data)

Wires together:
- ingest.py (canonicalize + units + __row_id)
- index.py  (semantic FAISS index)
- planner.py (NL → plan)
- retrieve.py (execute plan: filters / range+interpolate / semantic / plot)
- answer.py  (grounded answer; optional LLM rephrase)

Notes:
------
- Uses caching so building the index for the same file is fast on subsequent runs.
- Shows provenance (row_ids, filters, interpolation brackets) for trust.
- Provides CSV download of the exact rows used in the answer.
"""
from __future__ import annotations

import io
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd
import streamlit as st
import plotly.express as px

from ingest import ingest_file
from planner import plan_query
from retrieve import execute_plan
from answer import format_answer, llm_answer
from index import TabularIndexer, fetch_rows_by_id

def _file_bytes_and_name(upload) -> tuple[bytes, str]:
    name = getattr(upload, "name", "uploaded")
    data = upload.read()
    # rewind for future reads
    try:
        upload.seek(0)
    except Exception:
        pass
    return data, name


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@st.cache_resource(show_spinner=False)
def get_indexer(key: str, df: pd.DataFrame, meta: Dict[str, Any], model_name: str) -> TabularIndexer:
    idx = TabularIndexer(model_name=model_name)
    idx.build(df, meta)
    return idx


@st.cache_data(show_spinner=False)
def cache_ingest(data: bytes, name: str) -> tuple[pd.DataFrame, Dict[str, Any]]:
    # Use BytesIO so ingest_file can auto-detect type
    bio = io.BytesIO(data)
    bio.name = name
    df, meta = ingest_file(bio, out_dir="artifacts")
    return df, meta


def _render_plot(result_df: pd.DataFrame, plot_spec: Dict[str, Any]):
    if not plot_spec:
        return
    x = plot_spec.get("x")
    ys = plot_spec.get("y", [])
    kind = plot_spec.get("kind", "line")
    if not x or not ys:
        return
    for y in ys:
        try:
            if kind == "scatter":
                fig = px.scatter(result_df, x=x, y=y)
            else:
                fig = px.line(result_df, x=x, y=y)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"Plotting issue for {y} vs {x}: {e}")


st.set_page_config(page_title="Chat with your Table", layout="wide")
st.title("💬 Chat with your Table")
st.caption("Upload an Excel/CSV/JSON, then ask questions. Answers are grounded in exact rows.")

with st.sidebar:
    st.header("⚙️ Settings")
    embed_model = st.selectbox(
        "Embedding model", [
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/all-MiniLM-L12-v2",
        ], index=0
    )
    use_llm = st.toggle("Use LLM rephrase (OpenAI)", value=False, help="Requires OPENAI_API_KEY env var")
    top_k = st.slider("Top‑k rows for semantic", 1, 20, 5)
    st.markdown("---")
    st.write("**Tips**")
    st.write("• Numeric filters: `draft >= 3 and MCT < 0.4`\n• Range/interpolation: `draft = 3.2` (use the 'Range' tab)\n• Plot: `plot displacement vs draft`")

uploaded = st.file_uploader("Upload an Excel/CSV/JSON file", type=["xlsx", "xls", "csv", "json"], accept_multiple_files=False)

if not uploaded:
    st.info("Upload a file to get started. A hydrostatic table works great for testing.")
    st.stop()

raw_bytes, fname = _file_bytes_and_name(uploaded)
file_hash = _sha256(raw_bytes)[:10]
st.session_state.setdefault("file_key", f"{fname}-{file_hash}")
st.subheader(f"📄 {fname}")

with st.spinner("Loading table..."):
    df, meta = cache_ingest(raw_bytes, fname)

st.write("Preview:")
st.dataframe(df.head(20), use_container_width=True)

index_key = f"{st.session_state['file_key']}|{embed_model}"
with st.spinner("Preparing semantic index..."):
    indexer = get_indexer(index_key, df, meta, embed_model)

if "chat" not in st.session_state:
    st.session_state.chat = []  

chat_tab, range_tab, about_tab = st.tabs(["Chat", "Range/Interpolation", "About/Provenance"])

with chat_tab:
    q = st.text_input("Ask a question about the table")
    col_send, col_clear = st.columns([1, 1])
    with col_send:
        send = st.button("Send", type="primary", use_container_width=True)
    with col_clear:
        if st.button("Clear history", use_container_width=True):
            st.session_state.chat = []

    if send and q:
        schema = {"columns": [c for c in df.columns]}
        plan = plan_query(q, schema, use_llm=False)

        import re as _re
        m = _re.search(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([0-9]+(?:\.[0-9]+)?)", q)
        if plan.get("intent") == "semantic" and m and m.group(1) in df.columns:
            plan = {
                "intent": "range",
                "range": {"column": m.group(1), "value": float(m.group(2))},
                "target_columns": [c for c in df.columns if c not in ("__row_id", m.group(1))]
            }

        try:
            if plan.get("intent") == "semantic":
                plan["top_k"] = top_k
            res = execute_plan(df, plan, metadata=meta, indexer=indexer)
        except Exception as e:
            st.error(f"Execution error: {e}")
            res = None

        if res is not None:
            deterministic = format_answer(q, res, metadata=meta)
            final = deterministic
            if use_llm:
                try:
                    final = llm_answer(q, res, metadata=meta)
                except Exception as e:
                    st.warning(f"LLM rephrase failed, showing deterministic answer. Reason: {e}")
            st.session_state.chat.append({
                "q": q,
                "plan": plan,
                "result": res.to_dict() if hasattr(res, "to_dict") else None,
                "answer": final,
            })

    for turn in st.session_state.chat[::-1]: 
        with st.expander(f"Q: {turn['q']}", expanded=True):
            st.markdown("**Answer**")
            st.write(turn["answer"])
            if turn.get("result"):
                tbl = pd.DataFrame(turn["result"]["table"]) if turn["result"].get("table") else pd.DataFrame()
                if not tbl.empty:
                    st.markdown("**Rows used** (provenance)")
                    st.dataframe(tbl, use_container_width=True)
                    csv = tbl.to_csv(index=False).encode("utf-8")
                    st.download_button("Download rows as CSV", csv, file_name="answer_rows.csv")
                st.markdown("**Provenance (JSON)**")
                st.code(json.dumps(turn["result"].get("provenance", {}), indent=2))
            st.markdown("**Plan (JSON)**")
            st.code(json.dumps(turn.get("plan", {}), indent=2))

with range_tab:
    st.markdown("Use this to interpolate values at a specific x (e.g., `draft = 3.2`).")
    x_col = st.selectbox("X column (independent)", options=[c for c in df.columns if c != "__row_id"], index=0)
    x_val = st.number_input("Target x value", value=3.0, step=0.1)
    y_cols = st.multiselect("Y columns (dependent)", options=[c for c in df.columns if c not in ("__row_id", x_col)], default=[c for c in df.columns if c not in ("__row_id", x_col)][:3])
    if st.button("Interpolate", type="primary"):
        plan = {"intent": "range", "range": {"column": x_col, "value": float(x_val)}, "target_columns": y_cols}
        try:
            res = execute_plan(df, plan, metadata=meta)
            st.success("Computed interpolated values.")
            st.write("Result row:")
            st.dataframe(res.table, use_container_width=True)
            st.markdown("**Provenance**")
            st.code(json.dumps(res.provenance, indent=2))
        except Exception as e:
            st.error(f"Interpolation error: {e}")

with about_tab:
    st.subheader("About this app")
    st.write("This demo shows a Retrieval‑Augmented Generation pipeline for structured data (tables). It avoids hallucination by always displaying the exact rows used (provenance) and separating planning from execution.")
    st.write("**Modules:** ingest → index → planner → retrieve → answer")
    st.write("**Units:** extracted from headers like `Draft (m)` and preserved in answers.")
    st.write("**Caching:** indexing is cached per file hash + model for speed.")
    st.write("**Security:** data is processed locally in this app; enabling LLM rephrase will send the retrieved rows to your LLM provider.")
