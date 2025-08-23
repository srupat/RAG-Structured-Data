"""
Tabular semantic indexing with FAISS for RAG over structured data.

What this does
- Turn each row into a compact text representation (preserving values + units when known).
- Embed rows with SentenceTransformers.
- Build a FAISS index and save it with a stable mapping to DataFrame row ids.
- Reload the index and run top‑k semantic search.

"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import faiss
from sentence_transformers import SentenceTransformer

@dataclass
class SearchHit:
    row_id: int
    score: float
    text: str


class TabularIndexer:
    """Row-wise semantic index with FAISS for tabular RAG."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatIP] = None
        self.id_map: Optional[np.ndarray] = None  # faiss_id -> __row_id
        self.units: Dict[str, str] = {}
        self.columns: List[str] = []
        self.file_meta: Dict = {}
        self._dim: Optional[int] = None

    def build(
        self,
        df: pd.DataFrame,
        metadata: Dict,
        batch_size: int = 256,
        normalize_embeddings: bool = True,
        text_template: str = "row_id={row_id}; "
        "{kv_pairs}",
        include_nulls: bool = False,
        max_value_chars: int = 40,
    ) -> None:
        """
        Build a FAISS index from a pandas DataFrame.

        Parameters
        ----------
        df : canonicalized DataFrame from ingest_file (must contain __row_id)
        metadata : dict returned by ingest_file (uses metadata["artifacts"]["units"])
        batch_size : embedding batch size
        normalize_embeddings : cosine similarity if True (via L2-normalization)
        text_template : how to stringify a row before embedding
        include_nulls : include columns with NaN as explicit placeholders
        max_value_chars : truncate very long text values to keep row strings compact
        """
        assert "__row_id" in df.columns, "ingested df must include __row_id"
        self.units = metadata.get("artifacts", {}).get("units", {}) or {}
        self.columns = [c for c in df.columns if c != "__row_id"]
        self.file_meta = {
            k: metadata.get(k)
            for k in ("file_name", "file_sha256", "n_rows", "n_cols", "primary_key")
            if k in metadata
        }

        # Stringify rows
        row_texts: List[str] = []
        row_ids: List[int] = []
        for _, row in df.iterrows():
            row_id = int(row["__row_id"])  # provenance id
            parts: List[str] = []
            for col in self.columns:
                val = row[col]
                if pd.isna(val) and not include_nulls:
                    continue
                unit = self.units.get(col)
                # clip long values for safety
                sval = str(val)
                if len(sval) > max_value_chars:
                    sval = sval[: max_value_chars - 1] + "…"
                if unit:
                    parts.append(f"{col}={sval} {unit}")
                else:
                    parts.append(f"{col}={sval}")
            kv_pairs = "; ".join(parts)
            text = text_template.format(row_id=row_id, kv_pairs=kv_pairs)
            row_texts.append(text)
            row_ids.append(row_id)

        # Create embeddings
        self.model = SentenceTransformer(self.model_name)
        self._dim = int(self.model.get_sentence_embedding_dimension())

        # Embed in batches
        embs = self._embed_batches(row_texts, batch_size=batch_size)
        if normalize_embeddings:
            faiss.normalize_L2(embs)

        # Build FAISS index (inner product = cosine if normalized)
        self.index = faiss.IndexFlatIP(self._dim)
        self.index.add(embs)
        self.id_map = np.array(row_ids, dtype=np.int64)

    def search(self, query: str, top_k: int = 5, normalize_embeddings: bool = True) -> List[Dict]:
        """Semantic top-k search over rows. Returns list of dicts with row_id, score, and debug text."""
        assert self.index is not None and self.id_map is not None
        assert self.model is not None and self._dim is not None
        q_vec = self.model.encode([query], convert_to_numpy=True, show_progress_bar=False)
        if normalize_embeddings:
            faiss.normalize_L2(q_vec)
        scores, idxs = self.index.search(q_vec.astype("float32"), top_k)
        hits: List[Dict] = []
        for pos, (i, s) in enumerate(zip(idxs[0], scores[0])):
            if i == -1:
                continue
            row_id = int(self.id_map[i])
            hits.append({"rank": pos + 1, "row_id": row_id, "score": float(s)})
        return hits

    def save(self, out_dir: str | Path) -> None:
        """Save FAISS index, id map, and small metadata to a directory."""
        assert self.index is not None and self.id_map is not None
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out / "index.faiss"))
        np.save(out / "id_map.npy", self.id_map)
        meta = {
            "model_name": self.model_name,
            "dim": self._dim,
            "units": self.units,
            "columns": self.columns,
            "file_meta": self.file_meta,
        }
        with open(out / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, in_dir: str | Path) -> "TabularIndexer":
        in_dir = Path(in_dir)
        with open(in_dir / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(model_name=meta["model_name"])  # lazy-load model on first search
        obj._dim = int(meta["dim"]) if meta.get("dim") is not None else None
        obj.units = meta.get("units", {})
        obj.columns = meta.get("columns", [])
        obj.file_meta = meta.get("file_meta", {})

        obj.index = faiss.read_index(str(in_dir / "index.faiss"))
        obj.id_map = np.load(in_dir / "id_map.npy")
        obj.model = SentenceTransformer(obj.model_name)
        return obj

    def _embed_batches(self, texts: List[str], batch_size: int = 256) -> np.ndarray:
        assert self.model is not None
        all_vecs: List[np.ndarray] = []
        n = len(texts)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            vecs = self.model.encode(
                texts[start:end],
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            all_vecs.append(vecs.astype("float32"))
        return np.vstack(all_vecs)


def fetch_rows_by_id(df: pd.DataFrame, row_ids: Iterable[int]) -> pd.DataFrame:
    """Return the subset of df where __row_id is in row_ids, preserving order."""
    rid_series = pd.Series(list(row_ids))
    hit_df = df[df["__row_id"].isin(rid_series)]
    # preserve input order
    hit_df = hit_df.set_index("__row_id").loc[rid_series.values].reset_index()
    return hit_df

