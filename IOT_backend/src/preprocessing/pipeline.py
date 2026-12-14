from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from .cleaning import (
    convert_data_types,
    handle_missing_values,
    remove_duplicates,
    standardize_columns,
)
from .inspection import check_overlapping_records, compare_schemas, inspect_csv_file
from .loader import read_csv_file
from .validation import validate_dataframe


def _merge_counts(target: dict[str, int], source: dict[str, int]) -> None:
    """Accumulate per-chunk counts into a file-level report."""
    for key, value in source.items():
        target[key] = target.get(key, 0) + int(value)


def _sql_literal(value: str) -> str:
    """Safely embed a path/glob as a SQL string literal."""
    return "'" + str(value).replace("\\", "/").replace("'", "''") + "'"


def _parquet_rows(path: Path) -> int:
    return int(pq.ParquetFile(path).metadata.num_rows)


def _write_distinct_parquet(parts_glob: str, output_path: Path) -> int:
    """Exactly de-duplicate all part files with DuckDB and write one Parquet."""
    connection = duckdb.connect()
    try:
        connection.execute(
            "COPY ("
            f"SELECT DISTINCT * FROM read_parquet({_sql_literal(parts_glob)})"
            f") TO {_sql_literal(str(output_path))} "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        connection.close()
    return _parquet_rows(output_path)


def _write_empty_parquet(source_path: Path, output_path: Path) -> None:
    header = read_csv_file(source_path, nrows=0)
    assert isinstance(header, pd.DataFrame)
    header = standardize_columns(header)
    header["source_file"] = pd.Series(dtype="string")
    header.to_parquet(output_path, index=False)


def clean_file(
    source_path: Path,
    output_path: Path,
    *,
    chunksize: int,
    sample_rows: int | None = None,
) -> dict[str, Any]:
    rows_before = 0
    missing: dict[str, int] = {}
    invalid: dict[str, int] = {}
    validation_details: dict[str, set[str]] = {"observed_labels": set(), "unexpected_labels": set()}
    type_changes: dict[str, dict[str, str]] = {}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    reader = read_csv_file(source_path, chunksize=chunksize, nrows=sample_rows)
    if isinstance(reader, pd.DataFrame):
        chunks = [reader]
    else:
        chunks = reader
    with tempfile.TemporaryDirectory(prefix="graphshield_parts_") as temporary_dir:
        parts_dir = Path(temporary_dir)
        part_index = 0
        for chunk in chunks:
            rows_before += len(chunk)
            chunk = standardize_columns(chunk)
            chunk, chunk_missing = handle_missing_values(chunk)
            for column, details in chunk_missing.items():
                missing[column] = missing.get(column, 0) + int(details["count"])
            chunk, changes, conversion_issues = convert_data_types(chunk)
            type_changes.update(changes)
            _merge_counts(invalid, conversion_issues)
            validation = validate_dataframe(chunk)
            for key, value in validation.items():
                if isinstance(value, int):
                    invalid[key] = invalid.get(key, 0) + value
                elif isinstance(value, dict) and isinstance(value.get("count"), int):
                    invalid[key] = invalid.get(key, 0) + value["count"]
                elif key in validation_details and isinstance(value, list):
                    validation_details[key].update(str(item) for item in value)
            chunk, _within_chunk_duplicates = remove_duplicates(chunk)
            chunk = chunk.copy()
            chunk["source_file"] = source_path.name
            chunk.to_parquet(parts_dir / f"part_{part_index:05d}.parquet", index=False)
            part_index += 1

        if part_index:
            final_rows = _write_distinct_parquet(
                str(parts_dir / "part_*.parquet"), output_path
            )
        else:
            _write_empty_parquet(source_path, output_path)
            final_rows = 0

    duplicates_removed = rows_before - final_rows
    return {
        "original_rows": rows_before,
        "duplicate_rows": duplicates_removed,
        "removed_duplicates": duplicates_removed,
        "final_rows": final_rows,
        "final_columns": len(pq.ParquetFile(output_path).schema.names),
        "missing_values": missing,
        "data_type_changes": type_changes,
        "invalid_record_counts": invalid,
        "validation_details": {key: sorted(values) for key, values in validation_details.items()},
        "notes": [
            "Only exact full-row duplicates were removed.",
            "Repeated source/destination IP pairs were retained.",
            "Suspicious values are reported, not deleted.",
            "source_file identifies the capture a row came from.",
        ],
    }


def run_cleaning_pipeline(
    raw_dir: str | Path,
    cleaned_dir: str | Path,
    *,
    chunksize: int = 100_000,
    sample_rows: int | None = None,
) -> dict[str, Any]:
    raw_path, cleaned_path = Path(raw_dir), Path(cleaned_dir)
    files = sorted(raw_path.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {raw_path}")
    cleaned_path.mkdir(parents=True, exist_ok=True)

    inspections = [
        inspect_csv_file(file_path, chunksize=chunksize, nrows=sample_rows)
        for file_path in files
    ]
    report: dict[str, Any] = {
        "source_directory": str(raw_path),
        "inspection": inspections,
        "schema_comparison": compare_schemas(inspections),
        "sample_overlap_check": check_overlapping_records(
            files, max_rows_per_file=sample_rows or 50_000
        ),
        "files": {},
    }

    output_path = cleaned_path / "flows_clean.parquet"
    with tempfile.TemporaryDirectory(prefix="graphshield_files_") as temporary_dir:
        per_file_dir = Path(temporary_dir)
        for source_path in files:
            report["files"][source_path.name] = clean_file(
                source_path,
                per_file_dir / f"{source_path.stem}.parquet",
                chunksize=chunksize,
                sample_rows=sample_rows,
            )

        connection = duckdb.connect()
        try:
            connection.execute(
                "COPY ("
                "SELECT * FROM "
                f"read_parquet({_sql_literal(str(per_file_dir / '*.parquet'))}, union_by_name=true)"
                f") TO {_sql_literal(str(output_path))} "
                "(FORMAT PARQUET, COMPRESSION ZSTD)"
            )
        finally:
            connection.close()

    report["output_parquet"] = str(output_path)
    report["total_final_rows"] = _parquet_rows(output_path)
    report_path = cleaned_path / "cleaning_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Clean TON_IoT network CSV files with Pandas.")
    parser.add_argument("--raw-dir", type=Path, default=project_root / "data/raw")
    parser.add_argument("--cleaned-dir", type=Path, default=project_root / "data/processed")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--sample-rows", type=int, default=None, help="Limit rows per file for a safe trial run.")
    args = parser.parse_args()
    report = run_cleaning_pipeline(
        args.raw_dir, args.cleaned_dir, chunksize=args.chunksize, sample_rows=args.sample_rows
    )
    print(json.dumps({name: details["final_rows"] for name, details in report["files"].items()}, indent=2))
    print(f"Total final rows: {report['total_final_rows']:,}")
    print(f"Output: {report['output_parquet']}")


if __name__ == "__main__":
    main()
