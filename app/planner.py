"""
Query planner: from natural language to structured executable plan.

What it does:
1. Parse simple numeric filters directly (regex-based).
2. Otherwise, fallback to an LLM (OpenAI API) to produce a JSON plan.
3. Plans describe what the retriever should do: filter, range, aggregate, plot, or semantic search.

"""

from __future__ import annotations
import re
import json
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv
load_dotenv()

import os
import openai
openai.api_key = os.getenv("OPENAI_API_KEY")

FILTER_RE = re.compile(
    r"(?P<col>[a-zA-Z_][a-zA-Z0-9_]*)\s*(?P<op>>=|<=|=|<|>)\s*(?P<val>[0-9]+(?:\.[0-9]+)?)"
)
def _parse_numeric_filters(query: str, schema: Dict) -> List[Dict[str, Any]]:
    filters: List[Dict[str, Any]] = []
    for m in FILTER_RE.finditer(query):
        col = m.group("col").lower()
        if col in [c.lower() for c in schema.get("columns", [])]:
            filters.append({
                "column": col,
                "op": m.group("op"),
                "value": float(m.group("val"))
            })
    return filters

def plan_query(query: str, schema: Dict, use_llm: bool = False) -> Dict[str, Any]:
    """
    Convert a natural language query into a structured plan.

    Parameters
    ----------
    query : str
        User's natural language question.
    schema : dict
        Table schema, e.g. {"columns": ["draft", "displacement", ...]}
    use_llm : bool
        If True, call OpenAI to produce a richer plan when regex fails.

    Returns
    -------
    plan : dict
        Structured executable plan.
    """
    query_lower = query.lower()

    filters = _parse_numeric_filters(query_lower, schema)
    if filters:
        return {
            "intent": "filter",
            "filters": filters,
            "target_columns": schema.get("columns")
        }

    if "plot" in query_lower or "chart" in query_lower:
        # crude detection: look for two known columns
        cols = [c for c in schema.get("columns", []) if c.lower() in query_lower]
        if len(cols) >= 2:
            return {
                "intent": "plot",
                "plot": {"x": cols[-1], "y": [cols[0]], "kind": "line"}
            }

    if use_llm and openai is not None:
        prompt = f"""
        You are a planner. Convert the following user query into a JSON plan.
        Schema columns: {schema.get('columns')}
        User query: {query}
        Respond with JSON only, no explanation.
        """
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": prompt}]
        )
        try:
            plan = json.loads(resp["choices"][0]["message"]["content"])
            return plan
        except Exception:
            pass

    return {"intent": "semantic", "query": query, "top_k": 5}

