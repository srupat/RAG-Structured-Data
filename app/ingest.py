"""
Ingestion & canonicalization sample for tabular RAG over structured data.

What this does
- Accepts Excel (.xlsx), CSV, and JSON (records or table-like) from a path or file-like object 
- Normalizes column names (snake_case), trims whitespace, preserves original headers.
- Extracts units from headers like "Draft (m)" and stores a units map; keeps clean column keys without unit suffixes.
- Enforces dtypes: numeric columns -> float64/Int64, dates -> datetime64[ns], text -> string dtype.
- Adds a stable __row_id and file fingerprint (SHA256) to enable provenance.
- Persists a Parquet copy for speed and a schema.json with column metadata & units.
- Returns (DataFrame, metadata_dict).

"""
from __future__ import annotations

import io
import json
import re
import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

HEADER_UNIT_RE = re.compile(r"^(?P<name>.+?)\s*\((?P<unit>[^)]+)\)\s*$")
SNAKE_RE = re.compile(r"[^0-9a-zA-Z]+")

def _snake_case(name: str) -> str:
    name = name.strip()
    name = name.replace("%", "pct")
    # collapse non-alnum to underscore
    name = SNAKE_RE.sub("_", name)
    # collapse multiple underscores
    name = re.sub(r"_+", "_", name)
    return name.strip("_").lower()


def _extract_units(headers: List[str]) -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    """Parse headers like "Draft (m)" -> name="Draft", unit="m".
    Returns: (clean_headers, units_map_by_clean, original_header_map)
    """
    clean = []
    units: Dict[str, str] = {}
    original: Dict[str, str] = {}
    for h in headers:
        original[h] = h
        m = HEADER_UNIT_RE.match(str(h))
        if m:
            base = m.group("name").strip()
            unit = m.group("unit").strip()
            key = _snake_case(base)
            clean.append(key)
            units[key] = unit
        else:
            key = _snake_case(str(h))
            clean.append(key)
    # original_header_map: clean_key -> original header
    clean_to_original = { _snake_case(k if k in headers else k): v for v, k in original.items() }
    # The above may not map perfectly if headers already normalized; fallback below
    fallback = { _snake_case(h): h for h in headers }
    clean_to_original.update({k: fallback.get(k, k) for k in clean})
    return clean, units, clean_to_original


def _coerce_numeric(series: pd.Series) -> pd.Series:
    if series.dtype.kind in ("i", "u", "f"):
        return series
    s = series.astype(str).str.strip()
    s = s.replace({"": np.nan, "None": np.nan, "nan": np.nan})
    # remove common thousands separators
    s = s.str.replace(",", "", regex=False)
    # replace alternative decimal comma to dot if present
    if s.str.contains(r"\d,\d").any() and not s.str.contains(r"\.\d").any():
        s = s.str.replace(",", ".", regex=False)
    out = pd.to_numeric(s, errors="coerce")
    # if many values became NaN, keep as string
    nan_ratio = out.isna().mean()
    if nan_ratio > 0.4:
        return series.astype("string")
    return out.astype(float)


def _detect_dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    # only attempt on non-numeric
    if pd.api.types.is_numeric_dtype(series):
        return series
    try:
        parsed = pd.to_datetime(series, errors="coerce", infer_datetime_format=True)
        if parsed.notna().sum() >= 0.6 * len(series):
            return parsed
    except Exception:
        pass
    return series.astype("string")


@dataclass
class ColumnMeta:
    name: str
    original_name: str
    dtype: str
    unit: Optional[str]
    non_null: int
    nulls: int
    min: Optional[float] = None
    max: Optional[float] = None
    unique: Optional[int] = None


@dataclass
class TableMeta:
    file_name: str
    file_sha256: str
    n_rows: int
    n_cols: int
    columns: List[ColumnMeta]
    primary_key: Optional[str] = "__row_id"
    notes: Optional[str] = None


FileLike = Union[str, Path, io.BytesIO]

def ingest_file(
    file: FileLike,
    out_dir: Union[str, Path] = "artifacts",
    sheet_name: Optional[Union[str, int]] = 0,
    json_orient: Optional[str] = None,
    add_row_id: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """
    Load a table, canonicalize schema, enforce dtypes, extract units, and persist artifacts.

    Parameters
    ----------
    file : path or file-like
    out_dir : where to write parquet & schema.json
    sheet_name : Excel sheet index/name (if Excel)
    json_orient : if JSON, specify 'records' or 'table' when needed
    add_row_id : adds a monotonic __row_id for provenance

    Returns
    -------
    df : pandas.DataFrame (canonicalized)
    meta : dict (TableMeta as dict)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read bytes for hashing & type detection
    if isinstance(file, (str, Path)):
        file_path = Path(file)
        data = file_path.read_bytes()
        file_name = file_path.name
        suffix = file_path.suffix.lower()
    else:
        assert hasattr(file, "read"), "file-like must have .read()"
        data = file.read()
        if isinstance(file, io.BytesIO):
            file.seek(0)
        file_name = getattr(file, "name", "uploaded")
        suffix = Path(file_name).suffix.lower()

    sha256 = hashlib.sha256(data).hexdigest()

    # Load DataFrame
    buf = io.BytesIO(data)
    if suffix in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(buf, sheet_name=sheet_name, engine="openpyxl")
    elif suffix == ".csv":
        df = pd.read_csv(buf)
    elif suffix == ".json":
        if json_orient == "records":
            df = pd.read_json(buf, orient="records")
        else:
            # Try default; if fails, fallback to records
            try:
                df = pd.read_json(buf)
            except ValueError:
                buf.seek(0)
                df = pd.read_json(buf, orient="records")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    # Trim whitespace-only rows/cols if any (optional)
    df = df.dropna(how="all").copy()

    # Preserve original headers for metadata and try to extract units
    original_headers = list(df.columns)
    clean_headers, units_map, clean_to_original = _extract_units(original_headers)
    df.columns = clean_headers

    # Strip whitespace from string cells
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip()

    # Dtype enforcement: try numeric, then dates, else string
    enforced = {}
    for col in df.columns:
        s = df[col]
        s_num = _coerce_numeric(s)
        if pd.api.types.is_numeric_dtype(s_num):
            enforced[col] = s_num
        else:
            enforced[col] = _detect_dates(s)
    df = pd.DataFrame(enforced)

    # Prefer nullable integer where possible
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]) and df[col].dropna().apply(float.is_integer).all():
            df[col] = df[col].astype("Int64")

    # Add a stable row id if requested
    if add_row_id and "__row_id" not in df.columns:
        df.insert(0, "__row_id", pd.RangeIndex(start=1, stop=len(df) + 1, step=1, name="row"))

    # Build column metadata
    columns_meta: List[ColumnMeta] = []
    for col in df.columns:
        col_ser = df[col]
        dtype = str(col_ser.dtype)
        nn = int(col_ser.notna().sum())
        na = int(col_ser.isna().sum())
        unit = units_map.get(col)
        cmeta = ColumnMeta(
            name=col,
            original_name=clean_to_original.get(col, col),
            dtype=dtype,
            unit=unit,
            non_null=nn,
            nulls=na,
            unique=None,
        )
        # numeric stats
        if pd.api.types.is_numeric_dtype(col_ser):
            cmeta.min = float(col_ser.min()) if nn else None
            cmeta.max = float(col_ser.max()) if nn else None
        # unique count for short-text columns
        if (not pd.api.types.is_numeric_dtype(col_ser)) and nn and nn <= 10000:
            try:
                cmeta.unique = int(col_ser.nunique(dropna=True))
            except Exception:
                cmeta.unique = None
        columns_meta.append(cmeta)

    table_meta = TableMeta(
        file_name=file_name,
        file_sha256=sha256,
        n_rows=int(len(df)),
        n_cols=int(len(df.columns)),
        columns=columns_meta,
        primary_key="__row_id",
        notes="Units parsed from headers like 'Draft (m)'. Column names normalized to snake_case.",
    )

    # Persist artifacts
    parquet_path = out_dir / f"{Path(file_name).stem}-{sha256[:8]}.parquet"
    schema_path = out_dir / f"{Path(file_name).stem}-{sha256[:8]}-schema.json"

    try:
        df.to_parquet(parquet_path, index=False)
    except Exception as e:
        csv_path = out_dir / f"{Path(file_name).stem}-{sha256[:8]}.csv"
        df.to_csv(csv_path, index=False)
        parquet_path = csv_path

    # Serialize schema
    schema = asdict(table_meta)
    # Dataclasses nested lists -> dicts
    schema["columns"] = [asdict(c) for c in table_meta.columns]
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)

    meta_dict = {
        **schema,
        "artifacts": {
            "table_path": str(parquet_path),
            "schema_path": str(schema_path),
            "units": {k: v for k, v in units_map.items()},
        },
    }

    return df, meta_dict


