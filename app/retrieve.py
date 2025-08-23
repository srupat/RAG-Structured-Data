"""
Retriever & executor for tabular RAG over structured data.

What this does:
-------------------
- A single execute_plan(df, plan, metadata, indexer=None) entrypoint that:
  * Runs numeric filters precisely with pandas (>=, <=, <, >, =)
  * Handles range queries with optional linear interpolation (e.g., draft=3.2)
  * Runs semantic search via FAISS index (if provided) and returns exact rows
  * Emits a provenance bundle (row_ids, columns, values, method)
  * Provides an optional plot spec you can render in Streamlit/Plotly

- Helper:
  * `interpolate_at(df, x_col, x_value, y_cols)` → row with interpolated values + provenance of bracketing rows
  * `apply_filters(df, filters)` → exact pandas filtering from a numeric filter list

"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from index import TabularIndexer, fetch_rows_by_id

@dataclass
class RetrievalResult:
    intent: str
    table: pd.DataFrame
    provenance: Dict[str, Any]
    plot: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "intent": self.intent,
            "table": self.table.to_dict(orient="records"),
            "provenance": self.provenance,
        }
        if self.plot:
            out["plot"] = self.plot
        return out


_OPMAP = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
    "=": lambda a, b: a == b,
}

def apply_filters(df: pd.DataFrame, filters: List[Dict[str, Any]]) -> pd.DataFrame:
    """Apply a list of numeric filters to df using pandas. Each filter: {column, op, value}."""
    mask = pd.Series([True] * len(df), index=df.index)
    for f in filters:
        col = f["column"]
        op = f["op"]
        val = f["value"]
        if col not in df.columns:
            continue
        if op not in _OPMAP:
            continue
        # Ensure numeric comparison when possible
        series = pd.to_numeric(df[col], errors="coerce") if not pd.api.types.is_numeric_dtype(df[col]) else df[col]
        m = _OPMAP[op](series, val)
        mask = mask & m.fillna(False)
    return df[mask]


def _find_bracketing_rows(df: pd.DataFrame, x_col: str, x_value: float) -> Optional[Tuple[pd.Series, pd.Series]]:
    """Return (lower_row, upper_row) where lower[x_col] <= x_value <= upper[x_col]."""
    s = pd.to_numeric(df[x_col], errors="coerce")
    df2 = df.assign(_x=s).dropna(subset=["_x"]).sort_values("_x")
    if df2.empty:
        return None
    lower = df2[df2["_x"] <= x_value].tail(1)
    upper = df2[df2["_x"] >= x_value].head(1)
    if lower.empty or upper.empty:
        return None
    return lower.iloc[0], upper.iloc[0]


def interpolate_at(df: pd.DataFrame, x_col: str, x_value: float, y_cols: List[str]) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Linearly interpolate y_cols at x_value using the two bracketing rows in x_col.
    Returns the interpolated series (with __row_id = -1 and __interpolated=True) and provenance dict.
    """
    br = _find_bracketing_rows(df, x_col, x_value)
    if br is None:
        raise ValueError(f"Cannot interpolate: value {x_value} for {x_col} is out of bounds or data missing.")
    r1, r2 = br
    x1, x2 = float(r1[x_col]), float(r2[x_col])
    if x1 == x2:
        interp_vals = {c: r1[c] for c in y_cols}
    else:
        t = (x_value - x1) / (x2 - x1)
        interp_vals = {}
        for c in y_cols:
            if c not in df.columns or not pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce")):
                continue
            y1 = float(r1[c]) if pd.notna(r1[c]) else np.nan
            y2 = float(r2[c]) if pd.notna(r2[c]) else np.nan
            if np.isnan(y1) or np.isnan(y2):
                interp_vals[c] = np.nan
            else:
                interp_vals[c] = y1 + t * (y2 - y1)

    out = {c: np.nan for c in df.columns}
    out.update({x_col: x_value})
    out.update(interp_vals)
    out["__row_id"] = -1
    out["__interpolated"] = True
    row = pd.Series(out)

    provenance = {
        "method": "linear_interpolation",
        "x_col": x_col,
        "x_value": x_value,
        "rows_used": [int(r1.get("__row_id", -1)), int(r2.get("__row_id", -1))],
        "brackets": {
            "lower": {"row_id": int(r1.get("__row_id", -1)), x_col: float(r1[x_col]), **{c: (float(r1[c]) if pd.notna(r1[c]) and pd.api.types.is_number(r1[c]) else r1[c]) for c in y_cols if c in r1}},
            "upper": {"row_id": int(r2.get("__row_id", -1)), x_col: float(r2[x_col]), **{c: (float(r2[c]) if pd.notna(r2[c]) and pd.api.types.is_number(r2[c]) else r2[c]) for c in y_cols if c in r2}},
        },
    }
    return row, provenance


def execute_plan(
    df: pd.DataFrame,
    plan: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
    indexer: Optional[Any] = None,
) -> RetrievalResult:
    """
    Execute a structured plan over a DataFrame.

    Supported intents:
      - filter: apply numeric filters and return matching rows
      - range: interpolate dependent columns at x=value
      - semantic: semantic search fallback (requires TabularIndexer)
      - plot: return data and a simple plot spec (x, y, kind)
    """
    intent = plan.get("intent", "semantic")
    units = (metadata or {}).get("artifacts", {}).get("units", {})

    if intent == "filter":
        filters = plan.get("filters", [])
        out_df = apply_filters(df, filters)
        prov = {
            "method": "pandas_filter",
            "filters": filters,
            "rows_used": out_df["__row_id"].astype(int).tolist() if "__row_id" in out_df.columns else [],
            "units": units,
        }
        return RetrievalResult(intent="filter", table=out_df.reset_index(drop=True), provenance=prov)

    if intent == "range":
        r = plan.get("range", {})
        x_col = r.get("column")
        x_val = float(r.get("value"))
        y_cols = plan.get("target_columns") or [c for c in df.columns if c not in ("__row_id", x_col)]
        row, prov = interpolate_at(df, x_col, x_val, y_cols)
        out_df = pd.DataFrame([row])
        prov["units"] = {k: units.get(k) for k in [x_col, *y_cols]}
        return RetrievalResult(intent="range", table=out_df, provenance=prov)

    if intent == "semantic":
        query = plan.get("query") or plan.get("q") or ""
        top_k = int(plan.get("top_k", 5))
        if indexer is None or not hasattr(indexer, "search"):
            raise ValueError("Semantic plan requires an indexer with .search().")
        hits = indexer.search(query, top_k=top_k)
        row_ids = [h["row_id"] for h in hits]
        out_df = fetch_rows_by_id(df, row_ids)
        prov = {
            "method": "semantic_faiss",
            "query": query,
            "hits": hits,
            "rows_used": row_ids,
            "units": units,
        }
        return RetrievalResult(intent="semantic", table=out_df.reset_index(drop=True), provenance=prov)

    if intent == "plot":
        p = plan.get("plot", {})
        x = p.get("x")
        ys = p.get("y", [])
        kind = p.get("kind", "line")
        cols = [c for c in [x, *ys] if c in df.columns]
        out_df = df[cols].dropna()
        prov = {
            "method": "plot_project",
            "columns_used": cols,
            "units": {k: units.get(k) for k in cols},
        }
        plot_spec = {"x": x, "y": ys, "kind": kind}
        return RetrievalResult(intent="plot", table=out_df.reset_index(drop=True), provenance=prov, plot=plot_spec)

    # Fallback: no-op
    return RetrievalResult(intent="noop", table=df.head(0), provenance={"method": "noop"})


