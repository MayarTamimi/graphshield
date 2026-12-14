from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .loader import read_csv_file


def inspect_dataframe(dataframe: pd.DataFrame) -> dict[str, Any]:
    missing = dataframe.isna().sum()
    return {
        "shape": {"rows": int(dataframe.shape[0]), "columns": int(dataframe.shape[1])},
        "columns": list(dataframe.columns),
        "data_types": {column: str(dtype) for column, dtype in dataframe.dtypes.items()},
        "missing_values": {column: int(count) for column, count in missing.items()},
        "missing_percent": {
            column: round((int(count) / len(dataframe) * 100), 4) if len(dataframe) else 0.0
            for column, count in missing.items()
        },
    }


def inspect_csv_file(
    file_path: str | Path, *, chunksize: int = 100_000, nrows: int | None = None
) -> dict[str, Any]:
    row_count = 0
    missing_counts: defaultdict[str, int] = defaultdict(int)
    dtypes: dict[str, str] = {}
    columns: list[str] | None = None
    reader = read_csv_file(file_path, chunksize=chunksize, nrows=nrows)
    for chunk in reader: 
        row_count += len(chunk)
        columns = list(chunk.columns)
        dtypes = {column: str(dtype) for column, dtype in chunk.dtypes.items()}
        for column in columns:
            missing_counts.setdefault(column, 0)
        for column, count in chunk.isna().sum().items():
            missing_counts[column] += int(count)
    columns = columns or []
    return {
        "file": Path(file_path).name,
        "shape": {"rows": row_count, "columns": len(columns)},
        "columns": columns,
        "data_types": dtypes,
        "missing_values": dict(missing_counts),
        "missing_percent": {
            column: round(count / row_count * 100, 4) if row_count else 0.0
            for column, count in missing_counts.items()
        },
    }


def compare_schemas(inspections: Iterable[dict[str, Any]]) -> dict[str, Any]: #checks whether different CSV files have the same columns
    inspections = list(inspections)
    schemas = {item["file"]: item["columns"] for item in inspections}
    unique_schemas = {tuple(columns) for columns in schemas.values()}
    return {"schemas_match": len(unique_schemas) <= 1, "columns_by_file": schemas}


def check_overlapping_records( #estimates how many exact duplicate records exist across different CSV files
    file_paths: Iterable[str | Path], *, max_rows_per_file: int = 50_000
) -> dict[str, int]:
    seen: set[int] = set()
    overlaps: dict[str, int] = {}
    for file_path in file_paths:
        frame = read_csv_file(file_path, nrows=max_rows_per_file)
        assert isinstance(frame, pd.DataFrame)
        hashes = pd.util.hash_pandas_object(frame.astype("string"), index=False)
        overlap_count = sum(int(value in seen) for value in hashes)
        seen.update(int(value) for value in hashes)
        overlaps[Path(file_path).name] = overlap_count
    return overlaps
