"""
Retrieval optimizations & comparisons (ablation harness)

What this script does
---------------------
1) Loads your canonicalized table via `ingest.ingest_file`.
2) Builds multiple semantic indexes using different stringification strategies:
   - row_only:       "row_id=..; col=value [unit]; ..."
   - header_plus:    "Columns: <header list>. Row: ..." (adds schema context)
   - cell_facts:     "draft=3.0 => displacement=130; MCT=0.38; ..." (denser facts)
3) Optionally applies a hybrid rerank step: cosine score + keyword overlap on query terms/column names.
4) Evaluates on a small `eval.jsonl` set you author: each item has {"query", "expect_row_ids":[...]}
5) Reports Precision@1, MRR@K, and median/mean latency per strategy.

How to run
----------
python eval.py --data demo/hydrostatic_sample.xlsx --eval demo/eval.jsonl --top_k 5

"""
from __future__ import annotations

import io
import json
import time
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from ingest import ingest_file
from index import TabularIndexer

# -----------------------------
# Stringification strategies
# -----------------------------

def stringify_row_rowonly(row: pd.Series, columns: List[str], units: Dict[str,str], max_value_chars: int = 40) -> str:
    parts = []
    for c in columns:
        v = row[c]
        sval = str(v)
        if len(sval) > max_value_chars:
            sval = sval[: max_value_chars - 1] + "…"
        u = units.get(c)
        parts.append(f"{c}={sval} {u}" if u else f"{c}={sval}")
    return f"row_id={int(row['__row_id'])}; " + "; ".join(parts)


def stringify_row_headerplus(row: pd.Series, columns: List[str], units: Dict[str,str]) -> str:
    header = ", ".join([f"{c}({units.get(c)})" if units.get(c) else c for c in columns])
    return f"Columns: {header}. Row: " + stringify_row_rowonly(row, columns, units)


def stringify_row_cellfacts(row: pd.Series, columns: List[str], units: Dict[str,str]) -> str:
    # Emphasize key relationships as small implication facts
    # e.g., "draft=3.0m => displacement=130t; MCT=0.38"
    if not columns:
        return stringify_row_rowonly(row, columns, units)
    key = columns[0]  # treat first column as pivot (often 'draft')
    pivot_val = row[key]
    facts = []
    for c in columns[1:]:
        v = row[c]
        u = units.get(c)
        if pd.isna(v):
            continue
        facts.append(f"{c}={v}{(' '+u) if u else ''}")
    ukey = units.get(key)
    return f"{key}={pivot_val}{(' '+ukey) if ukey else ''} => " + "; ".join(facts)


STRATEGIES = {
    "row_only": stringify_row_rowonly,
    "header_plus": stringify_row_headerplus,
    "cell_facts": stringify_row_cellfacts,
}

# -----------------------------
# Minimal keyword-overlap reranker (hybrid)
# -----------------------------

def keyword_overlap_score(query: str, text: str) -> float:
    q = set([t for t in query.lower().replace("="," ").replace(">"," ").replace("<"," ").split() if t.isalpha()])
    t = set([w for w in text.lower().split() if w.isalpha()])
    if not q:
        return 0.0
    return len(q & t) / len(q)


# -----------------------------
# Index builder that accepts a custom row stringifier
# -----------------------------

def build_index_with_strategy(df: pd.DataFrame, meta: Dict[str,Any], model_name: str, strategy: str) -> Tuple[TabularIndexer, List[str]]:
    idx = TabularIndexer(model_name=model_name)
    # monkey-patch: create row_texts then feed into internal encoder
    columns = [c for c in df.columns if c != "__row_id"]
    units = meta.get("artifacts", {}).get("units", {}) or {}
    fn = STRATEGIES[strategy]
    row_texts = [fn(r, columns, units) for _, r in df.iterrows()]

    # Use the model encoder from TabularIndexer by calling its private embed
    idx.model = __import__("sentence_transformers").SentenceTransformer(model_name)
    idx._dim = int(idx.model.get_sentence_embedding_dimension())
    import faiss
    embs = []
    for start in range(0, len(row_texts), 256):
        chunk = row_texts[start:start+256]
        vecs = idx.model.encode(chunk, convert_to_numpy=True, show_progress_bar=False).astype("float32")
        embs.append(vecs)
    embs = np.vstack(embs)
    faiss.normalize_L2(embs)
    idx.index = faiss.IndexFlatIP(idx._dim)
    idx.index.add(embs)
    idx.id_map = df["__row_id"].astype(np.int64).to_numpy()
    idx.units = units
    idx.columns = columns
    idx.file_meta = {"file_name": meta.get("file_name"), "file_sha256": meta.get("file_sha256")}
    return idx, row_texts


# -----------------------------
# Metrics
# -----------------------------

def precision_at_1(expected: List[int], predicted_row_ids: List[int]) -> float:
    return 1.0 if predicted_row_ids and predicted_row_ids[0] in expected else 0.0


def mrr_at_k(expected: List[int], predicted_row_ids: List[int], k: int = 5) -> float:
    for rank, rid in enumerate(predicted_row_ids[:k], start=1):
        if rid in expected:
            return 1.0 / rank
    return 0.0


# -----------------------------
# Main eval
# -----------------------------

def main(args):
    # 1) Load data
    df, meta = ingest_file(args.data)

    # 2) Load eval set
    eval_items = []
    with open(args.eval, "r", encoding="utf-8") as f:
        for line in f:
            eval_items.append(json.loads(line))

    # 3) Build indexes per strategy
    model = args.model
    built = {}
    for strat in args.strategies:
        idx, row_texts = build_index_with_strategy(df, meta, model, strat)
        built[strat] = (idx, row_texts)

    # 4) Evaluate
    report = {}
    for strat, (idx, row_texts) in built.items():
        p1s, mrrs, lats = [], [], []
        for item in tqdm(eval_items, desc=f"{strat}"):
            q = item["query"]
            expect = item.get("expect_row_ids", [])
            t0 = time.time()
            hits = idx.search(q, top_k=args.top_k)
            # Hybrid rerank (optional)
            if args.hybrid:
                # get debug texts for the top_k rows
                rid_to_text = {int(rid): row_texts[np.where(idx.id_map==rid)[0][0]] for rid in [h['row_id'] for h in hits]}
                rescored = []
                for h in hits:
                    rid = int(h["row_id"])
                    kw = keyword_overlap_score(q, rid_to_text[rid])
                    # weighted sum: 0.8*semantic + 0.2*keyword
                    score = 0.8*float(h["score"]) + 0.2*kw
                    rescored.append((rid, score))
                # sort desc
                rescored.sort(key=lambda x: x[1], reverse=True)
                pred = [rid for rid,_ in rescored]
            else:
                pred = [int(h["row_id"]) for h in hits]
            lat = (time.time() - t0) * 1000.0
            lats.append(lat)
            p1s.append(precision_at_1(expect, pred))
            mrrs.append(mrr_at_k(expect, pred, k=args.top_k))
        report[strat] = {
            "precision@1": float(np.mean(p1s)),
            "mrr@k": float(np.mean(mrrs)),
            "latency_ms_mean": float(np.mean(lats)),
            "latency_ms_median": float(np.median(lats)),
            "n": len(eval_items),
        }

    # 5) Print summary table
    print("\n=== Retrieval Comparison ===")
    for strat, stats in report.items():
        print(f"\n[{strat}] top_k={args.top_k} hybrid={args.hybrid}")
        for k,v in stats.items():
            print(f"  {k:18s}: {v:.4f}" if isinstance(v,float) else f"  {k:18s}: {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to Excel/CSV/JSON file")
    ap.add_argument("--eval", required=True, help="Path to eval.jsonl with {query, expect_row_ids}")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--strategies", nargs="+", default=["row_only","header_plus","cell_facts"], choices=list(STRATEGIES.keys()))
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--hybrid", action="store_true", help="Enable hybrid rerank (semantic + keyword)")
    args = ap.parse_args()
    main(args)
