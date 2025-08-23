"""
Answerer & guardrails for RAG over structured (tabular) data.

What it does:
----
Turn a RetrievalResult (from retrieve.execute_plan) into a grounded, non-hallucinated answer string.

What you get
------------
- `format_answer(...)`: deterministic (no-LLM) renderer that explains filters, units, and (if present) interpolation steps using provenance.
- `llm_answer(...)`: optional LLM rephraser that is hard-guardrailed to only use provided rows/values.
- Clean, consistent units/rounding with sensible defaults.
- Refusals/clarifications when there is no supporting data.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import os

from dotenv import load_dotenv
load_dotenv()

import openai
openai.api_key = os.getenv("OPENAI_API_KEY")

def _sigfig(x: float, n: int = 3) -> float:
    if x == 0 or np.isnan(x):
        return x
    d = int(math.floor(math.log10(abs(x))))
    power = n - d - 1
    return round(x, power)


def _fmt_number(x: Any, sigfigs: int = 3) -> str:
    try:
        xf = float(x)
    except Exception:
        return str(x)
    if np.isnan(xf):
        return "NA"
    return ("%g" % _sigfig(xf, sigfigs))


def _unit_of(metadata: Dict[str, Any], col: str) -> Optional[str]:
    return (metadata or {}).get("artifacts", {}).get("units", {}).get(col)


def _join_cols(cols: List[str]) -> str:
    if not cols:
        return ""
    if len(cols) == 1:
        return cols[0]
    return ", ".join(cols[:-1]) + f" and {cols[-1]}"


def format_answer(user_question: str, result, metadata: Optional[Dict[str, Any]] = None, sigfigs: int = 3) -> str:
    """Produce a grounded natural language answer using only `result.table` and `result.provenance`.

    - Never invent values. If table is empty, ask for a refinement.
    - Show units and, when applicable, interpolation steps.
    - Keep it concise and reproducible.
    """
    intent = getattr(result, "intent", "")
    df = getattr(result, "table", pd.DataFrame())
    prov = getattr(result, "provenance", {}) or {}

    if df is None or df.empty:
        col_dicts = (metadata or {}).get("columns", [])
        if col_dicts and isinstance(col_dicts[0], dict):
            cols = [c.get("name") for c in col_dicts]
        else:
            cols = [str(c) for c in col_dicts] 
        hint = f"I couldn't find matching rows. Try specifying a filter on: {', '.join(cols[:8])}"
        return hint

    def col_with_unit(c: str) -> str:
        unit = _unit_of(metadata, c)
        return f"{c} ({unit})" if unit else c

    if intent == "filter":
        filters = prov.get("filters", [])
        fparts = [f"{f['column']} {f['op']} {f['value']}" for f in filters if {'column','op','value'} <= set(f)]
        header = "Filtered rows" + (f" for: {'; '.join(fparts)}" if fparts else "")
        
        preview = df.head(10)
        cols_show = [c for c in df.columns if c != "__row_id"]
        
        bullets: List[str] = []
        for _, r in preview.iterrows():
            rid = int(r.get("__row_id", -1))
            parts = []
            for c in cols_show[:6]:
                parts.append(f"{col_with_unit(c)}={_fmt_number(r[c], sigfigs)}")
            bullets.append(f"• row_id={rid}: " + "; ".join(parts))
        extra = "" if len(df) <= 10 else f" (+{len(df)-10} more)"
        return f"{header}. Showing {min(10, len(df))} of {len(df)} rows{extra}..\n" + "\n".join(bullets)

    if intent == "range":
        x_col = prov.get("x_col") or prov.get("range", {}).get("column")
        x_val = prov.get("x_value")
        row = df.iloc[0]
        y_cols = [c for c in df.columns if c not in ("__row_id", "__interpolated", x_col)]
        
        y_parts = [f"{col_with_unit(c)}={_fmt_number(row[c], sigfigs)}" for c in y_cols]
        x_part = f"{col_with_unit(x_col)}={_fmt_number(x_val, sigfigs)}"
        ans = f"At {x_part}, interpolated values are: " + "; ".join(y_parts) + "."
        
        br = prov.get("brackets", {})
        lower, upper = br.get("lower"), br.get("upper")
        if lower and upper:
            lvals = ", ".join([f"{k}={_fmt_number(v, sigfigs)}" for k, v in lower.items() if k not in ("row_id",)])
            uvals = ", ".join([f"{k}={_fmt_number(v, sigfigs)}" for k, v in upper.items() if k not in ("row_id",)])
            ans += f"\nUsing linear interpolation between row {lower.get('row_id')} ({lvals}) and row {upper.get('row_id')} ({uvals})."
        return ans

    if intent == "semantic":
        hits = prov.get("hits", [])
        header = f"Top {len(df)} matching rows (semantic search)."
        lines = [header]
        for i, (_, r) in enumerate(df.iterrows(), start=1):
            rid = int(r.get("__row_id", -1))
            cols_show = [c for c in df.columns if c != "__row_id"][:6]
            parts = "; ".join(f"{col_with_unit(c)}={_fmt_number(r[c], sigfigs)}" for c in cols_show)
            score = next((h.get("score") for h in hits if h.get("row_id") == rid), None)
            score_str = f" (score={score:.3f})" if isinstance(score, (float,int)) else ""
            lines.append(f"{i}. row_id={rid}{score_str}: {parts}")
        return "\n".join(lines)

    if intent == "plot":
        spec = getattr(result, "plot", {}) or {}
        x = spec.get("x"); ys = spec.get("y", [])
        return f"Prepared plot data for {_join_cols(ys)} vs {x}. Use your plotting layer to render."

    preview = df.head(5)
    return "Here are the first rows I used:\n" + preview.to_string(index=False)


SYSTEM_POLICY = (
    "You are a careful data assistant. You MUST answer only using the provided 'table' JSON and 'provenance'. "
    "If information is not present, say 'Not available in the retrieved rows'. Do not fabricate numbers, rows, or units. "
    "Include units exactly as given when you mention a value. Keep answers concise."
)

def llm_answer(user_question: str, result, metadata: Optional[Dict[str, Any]] = None, model: str = "gpt-4o-mini", max_tokens: int = 300) -> str:
    """Guardrailed LLM answer: passes only the retrieved rows and provenance; forbids invention.
    If OpenAI SDK is unavailable, falls back to `format_answer`.
    """
    if openai is None:
        return format_answer(user_question, result, metadata)

    df = getattr(result, "table", pd.DataFrame())
    prov = getattr(result, "provenance", {}) or {}

    if df is None or df.empty:
        return format_answer(user_question, result, metadata)

    # Compact JSON payloads (cap rows to reduce tokens but keep top 20)
    rows = df.head(20).to_dict(orient="records")
    payload = {
        "intent": getattr(result, "intent", ""),
        "columns": list(df.columns),
        "table": rows,
        "provenance": prov,
        "units": (metadata or {}).get("artifacts", {}).get("units", {}),
        "instructions": "Do not add values not in 'table'. If interpolated, mention it explicitly."
    }

    user = (
        f"Question: {user_question}\n"
        "Answer ONLY using fields and values from the JSON below."
    )

    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_POLICY},
                {"role": "user", "content": user},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
            ],
            temperature=0,
            max_tokens=max_tokens,
        )
        text = resp["choices"][0]["message"]["content"].strip()
        return text
    except Exception:
        return format_answer(user_question, result, metadata)


