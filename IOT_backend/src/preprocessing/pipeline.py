from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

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


def _remove_duplicates_across_chunks(
    dataframe: pd.DataFrame, cursor: sqlite3.Cursor
) -> tuple[pd.DataFrame, int]:
    canonical_rows = dataframe.to_json(orient="records", lines=True, date_format="iso").splitlines()
    keep_positions: list[int] = []
    duplicates = 0
    for position, record in enumerate(canonical_rows):
        try:
            cursor.execute("INSERT INTO seen_records (record) VALUES (?)", (record,))
            keep_positions.append(position)
        except sqlite3.IntegrityError:
            duplicates += 1
    return dataframe.iloc[keep_positions].copy(), duplicates


def clean_file(
    source_path: Path,
    output_path: Path,
    *,
    chunksize: int,
    sample_rows: int | None = None,
) -> dict[str, Any]:
    rows_before = rows_after = duplicates_removed = 0
    missing: dict[str, int] = {}
    invalid: dict[str, int] = {}
    validation_details: dict[str, set[str]] = {"observed_labels": set(), "unexpected_labels": set()}
    type_changes: dict[str, dict[str, str]] = {}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    reader = read_csv_file(source_path, chunksize=chunksize, nrows=sample_rows)
    with tempfile.TemporaryDirectory(prefix="graphshield_dedup_") as temporary_dir:
        database = sqlite3.connect(Path(temporary_dir) / "seen_records.sqlite")
        cursor = database.cursor()
        cursor.execute("CREATE TABLE seen_records (record TEXT PRIMARY KEY) WITHOUT ROWID")
        first_chunk = True
        for chunk in reader:  # type: ignore[union-attr]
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
            chunk, within_chunk_duplicates = remove_duplicates(chunk)
            chunk, cross_chunk_duplicates = _remove_duplicates_across_chunks(chunk, cursor)
            duplicates_removed += within_chunk_duplicates + cross_chunk_duplicates
            rows_after += len(chunk)
            chunk.to_csv(output_path, mode="w" if first_chunk else "a", header=first_chunk, index=False, encoding="utf-8")
            first_chunk = False
        database.commit()
        database.close()

    return {
        "original_rows": rows_before,
        "duplicate_rows": duplicates_removed,
        "removed_duplicates": duplicates_removed,
        "final_rows": rows_after,
        "final_columns": len(pd.read_csv(output_path, nrows=0).columns) if output_path.exists() else 0,
        "missing_values": missing,
        "data_type_changes": type_changes,
        "invalid_record_counts": invalid,
        "validation_details": {key: sorted(values) for key, values in validation_details.items()},
        "notes": [
            "Only exact full-row duplicates were removed.",
            "Repeated source/destination IP pairs were retained.",
            "Suspicious values are reported, not deleted.",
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

    inspections = [inspect_csv_file(file_path, chunksize=chunksize) for file_path in files]
    report: dict[str, Any] = {
        "source_directory": str(raw_path),
        "inspection": inspections,
        "schema_comparison": compare_schemas(inspections),
        "sample_overlap_check": check_overlapping_records(files),
        "files": {},
    }
    for source_path in files:
        report["files"][source_path.name] = clean_file(
            source_path,
            cleaned_path / source_path.name,
            chunksize=chunksize,
            sample_rows=sample_rows,
        )
    report_path = cleaned_path / "cleaning_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean TON_IoT network CSV files with Pandas.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--cleaned-dir", type=Path, default=Path("data/cleaned"))
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--sample-rows", type=int, default=None, help="Limit rows per file for a safe trial run.")
    args = parser.parse_args()
    report = run_cleaning_pipeline(
        args.raw_dir, args.cleaned_dir, chunksize=args.chunksize, sample_rows=args.sample_rows
    )
    print(json.dumps({name: details["final_rows"] for name, details in report["files"].items()}, indent=2))


if __name__ == "__main__":
    main()
