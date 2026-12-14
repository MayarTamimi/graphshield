"""Memory-conscious exploration summary for cleaned TON_IoT CSV files."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


def build_exploration_report(data_dir: str | Path, *, chunksize: int = 100_000) -> dict[str, Any]:
    """Aggregate exploratory statistics without loading every flow into memory."""
    directory = Path(data_dir)
    files = sorted(directory.glob("Network_dataset_*.csv"))
    if not files:
        raise FileNotFoundError(f"No cleaned CSV files found in {directory}")

    categorical_columns = ["label", "type", "proto", "service", "conn_state"]
    numeric_columns = ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts"]
    categories = {column: Counter() for column in categorical_columns}
    source_ips: Counter[str] = Counter()
    destination_ips: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    stats = {
        column: {"count": 0, "sum": 0.0, "sum_sq": 0.0, "min": math.inf, "max": -math.inf}
        for column in numeric_columns
    }
    file_rows: dict[str, int] = {}
    earliest: pd.Timestamp | None = None
    latest: pd.Timestamp | None = None

    for file_path in files:
        rows = 0
        for chunk in pd.read_csv(file_path, chunksize=chunksize, low_memory=False):
            rows += len(chunk)
            missing.update({column: int(value) for column, value in chunk.isna().sum().items()})
            timestamps = pd.to_datetime(chunk["ts"], utc=True, errors="coerce").dropna()
            if not timestamps.empty:
                earliest = timestamps.min() if earliest is None else min(earliest, timestamps.min())
                latest = timestamps.max() if latest is None else max(latest, timestamps.max())
            for column in categorical_columns:
                categories[column].update(chunk[column].dropna().astype(str))
            source_ips.update(chunk["src_ip"].dropna().astype(str))
            destination_ips.update(chunk["dst_ip"].dropna().astype(str))
            for column in numeric_columns:
                values = pd.to_numeric(chunk[column], errors="coerce").dropna()
                if values.empty:
                    continue
                stats[column]["count"] += len(values)
                stats[column]["sum"] += float(values.sum())
                stats[column]["sum_sq"] += float((values**2).sum())
                stats[column]["min"] = min(stats[column]["min"], float(values.min()))
                stats[column]["max"] = max(stats[column]["max"], float(values.max()))
        file_rows[file_path.name] = rows

    total_rows = sum(file_rows.values())
    numeric_summary: dict[str, dict[str, float | int | None]] = {}
    for column, value in stats.items():
        count = value["count"]
        mean = value["sum"] / count if count else None
        variance = max(value["sum_sq"] / count - mean**2, 0) if mean is not None else None
        numeric_summary[column] = {
            "count": count,
            "mean": mean,
            "std": math.sqrt(variance) if variance is not None else None,
            "min": value["min"] if count else None,
            "max": value["max"] if count else None,
        }
    return {
        "total_rows": total_rows,
        "rows_by_file": file_rows,
        "time_coverage_utc": {"start": str(earliest), "end": str(latest)},
        "categorical_counts": {column: dict(counter.most_common()) for column, counter in categories.items()},
        "top_source_ips": source_ips.most_common(20),
        "top_destination_ips": destination_ips.most_common(20),
        "missing_values": dict(missing),
        "missing_percent": {
            column: round(count / total_rows * 100, 4) if total_rows else 0.0
            for column, count in missing.items()
        },
        "numeric_summary": numeric_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile cleaned TON_IoT network CSVs.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/cleaned"))
    parser.add_argument("--output", type=Path, default=Path("data/cleaned/exploration_report.json"))
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    report = build_exploration_report(args.data_dir, chunksize=args.chunksize)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"rows": report["total_rows"], "time_coverage_utc": report["time_coverage_utc"]}, indent=2))


if __name__ == "__main__":
    main()
