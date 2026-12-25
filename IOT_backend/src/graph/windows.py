"""Assign hourly graph windows and validate split isolation."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .schema import (
    DEFAULT_WINDOW,
    SOURCE_FILE_COLUMN,
    SPLITS,
    WINDOW_KEY_COLUMN,
    WINDOW_START_COLUMN,
    WINDOW_START_FORMAT,
)

_WINDOW_PATTERN = re.compile(r"^(\d+)\s*([a-zA-Z]+)$")
_WINDOW_UNITS = {
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
    "d": 86400,
    "day": 86400,
    "days": 86400,
}


def window_to_seconds(text: str) -> int:
    """Convert a window such as ``'1h'`` or ``'30 minutes'`` into seconds."""
    match = _WINDOW_PATTERN.match(str(text).strip())
    if match is None or match.group(2).lower() not in _WINDOW_UNITS:
        raise ValueError(f"window must look like '1h' or '30 minutes', got {text!r}")
    value = int(match.group(1)) * _WINDOW_UNITS[match.group(2).lower()]
    if value <= 0:
        raise ValueError(f"window must be positive, got {text!r}")
    return value


def _sql_literal(value: str | Path) -> str:
    return "'" + str(value).replace("\\", "/").replace("'", "''") + "'"


def _format_window_start(timestamps: pd.Series) -> pd.Series:
    return timestamps.dt.tz_convert("UTC").dt.strftime(WINDOW_START_FORMAT)


def assign_windows(
    frame: pd.DataFrame,
    *,
    split: str,
    window: str = DEFAULT_WINDOW,
) -> pd.DataFrame:
    """Return a copy of ``frame`` with aligned ``window_start`` and ``window_key``."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    window_seconds = window_to_seconds(window)
    missing = {"ts", SOURCE_FILE_COLUMN}.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    result = frame.copy()
    timestamps = pd.to_datetime(result["ts"], utc=True)
    epoch_seconds = (
        timestamps - pd.Timestamp("1970-01-01", tz="UTC")
    ) // pd.Timedelta(seconds=1)
    start_epoch = (epoch_seconds // window_seconds) * window_seconds
    window_start = pd.to_datetime(start_epoch, unit="s", utc=True)
    result[WINDOW_START_COLUMN] = window_start
    start_iso = _format_window_start(window_start)
    source_file = result[SOURCE_FILE_COLUMN].astype("string")
    result[WINDOW_KEY_COLUMN] = split + ":" + source_file + ":" + start_iso
    return result


def summarize_windows(
    parquet_path: str | Path,
    *,
    split: str,
    window: str = DEFAULT_WINDOW,
) -> pd.DataFrame:
    """Group one split's flows into windows and return per-window counts."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split parquet was not found: {path}")
    window_seconds = window_to_seconds(window)
    query = f"""
    WITH windowed AS (
        SELECT source_file, ts, label, src_ip,
               to_timestamp(floor(epoch(ts) / ?) * ?) AS window_start
        FROM read_parquet({_sql_literal(path)})
    )
    SELECT source_file,
           window_start,
           strftime(window_start, '%Y-%m-%dT%H:%M:%SZ') AS window_start_iso,
           count(*) AS row_count,
           min(ts) AS min_ts,
           max(ts) AS max_ts,
           count(*) FILTER (WHERE label = 1) AS attack_flow_count,
           count(*) FILTER (WHERE label = 0) AS normal_flow_count,
           count(DISTINCT src_ip) FILTER (WHERE label = 1) AS attack_src_devices
    FROM windowed
    GROUP BY source_file, window_start
    ORDER BY window_start, source_file
    """
    connection = duckdb.connect()
    try:
        connection.execute("SET TimeZone = 'UTC'")
        frame: pd.DataFrame = connection.execute(
            query, [window_seconds, window_seconds]
        ).fetchdf()
    finally:
        connection.close()
    frame.insert(0, "split", split)
    frame[WINDOW_START_COLUMN] = pd.to_datetime(frame[WINDOW_START_COLUMN], utc=True)
    frame[WINDOW_KEY_COLUMN] = (
        split
        + ":"
        + frame[SOURCE_FILE_COLUMN].astype("string")
        + ":"
        + frame["window_start_iso"].astype("string")
    )
    ordered = [
        "split",
        SOURCE_FILE_COLUMN,
        WINDOW_START_COLUMN,
        "window_start_iso",
        WINDOW_KEY_COLUMN,
        "row_count",
        "min_ts",
        "max_ts",
        "attack_flow_count",
        "normal_flow_count",
        "attack_src_devices",
    ]
    return frame[ordered]


def validate_windows(
    windows_by_split: Mapping[str, pd.DataFrame],
    *,
    window: str = DEFAULT_WINDOW,
) -> dict[str, Any]:
    """Check that windows are well-formed and never mix splits."""
    window_seconds = window_to_seconds(window)
    required_columns = {
        SOURCE_FILE_COLUMN,
        WINDOW_START_COLUMN,
        WINDOW_KEY_COLUMN,
        "row_count",
    }
    checks = {
        "required_columns_present": True,
        "all_windows_nonempty": True,
        "window_keys_unique": True,
        "window_keys_match_fields": True,
        "window_start_aligned": True,
        "single_source_file_per_window": True,
        "single_split_per_window": True,
    }
    violations: dict[str, list[str]] = {name: [] for name in checks}
    seen_keys: dict[str, str] = {}
    sources_by_key: dict[str, set[str]] = {}
    splits_by_key: dict[str, set[str]] = {}
    source_windows: dict[tuple[str, str], set[str]] = {}
    counts_by_split: dict[str, int] = {}
    attack_by_split: dict[str, int] = {}
    total_windows = 0
    total_flows = 0
    attack_windows = 0

    for split, frame in windows_by_split.items():
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        missing = required_columns.difference(frame.columns)
        if missing:
            checks["required_columns_present"] = False
            violations["required_columns_present"].append(
                f"{split}: missing {sorted(missing)}"
            )
            counts_by_split[split] = 0
            attack_by_split[split] = 0
            continue
        counts_by_split[split] = int(len(frame))
        attack_by_split[split] = int(
            (frame["attack_flow_count"] > 0).sum()
            if "attack_flow_count" in frame.columns
            else 0
        )
        total_windows += len(frame)
        attack_windows += attack_by_split[split]
        for row in frame.itertuples(index=False):
            key = str(getattr(row, WINDOW_KEY_COLUMN))
            source_file = str(getattr(row, SOURCE_FILE_COLUMN))
            start = pd.Timestamp(getattr(row, WINDOW_START_COLUMN))
            start = (
                start.tz_localize("UTC")
                if start.tzinfo is None
                else start.tz_convert("UTC")
            )
            start_iso = start.strftime(WINDOW_START_FORMAT)
            row_count = int(getattr(row, "row_count"))
            total_flows += row_count
            if row_count <= 0:
                checks["all_windows_nonempty"] = False
                violations["all_windows_nonempty"].append(key)
            if key in seen_keys:
                checks["window_keys_unique"] = False
                violations["window_keys_unique"].append(key)
            seen_keys[key] = split
            expected_key = f"{split}:{source_file}:{start_iso}"
            if key != expected_key:
                checks["window_keys_match_fields"] = False
                violations["window_keys_match_fields"].append(key)
            if int(start.timestamp()) % window_seconds != 0:
                checks["window_start_aligned"] = False
                violations["window_start_aligned"].append(key)
            sources_by_key.setdefault(key, set()).add(source_file)
            splits_by_key.setdefault(key, set()).add(split)
            source_window = (source_file, start_iso)
            source_windows.setdefault(source_window, set()).add(split)

    if any(len(values) > 1 for values in sources_by_key.values()):
        checks["single_source_file_per_window"] = False
        violations["single_source_file_per_window"].extend(
            key for key, values in sources_by_key.items() if len(values) > 1
        )
    if any(len(values) > 1 for values in splits_by_key.values()):
        checks["single_split_per_window"] = False
        violations["single_split_per_window"].extend(
            key for key, values in splits_by_key.items() if len(values) > 1
        )

    shared_source_windows = {
        source_window: splits
        for source_window, splits in source_windows.items()
        if len(splits) > 1
    }
    shared_by_pair: dict[str, int] = {}
    for splits in shared_source_windows.values():
        ordered = sorted(splits)
        for index, first in enumerate(ordered):
            for second in ordered[index + 1 :]:
                pair = f"{first}|{second}"
                shared_by_pair[pair] = shared_by_pair.get(pair, 0) + 1

    return {
        "window": window,
        "window_seconds": window_seconds,
        "total_windows": total_windows,
        "windows_by_split": counts_by_split,
        "attack_windows_by_split": attack_by_split,
        "attack_windows": attack_windows,
        "total_flows": total_flows,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "violations": {
            name: values[:10] for name, values in violations.items() if values
        },
        "shared_source_windows_across_splits": len(shared_source_windows),
        "shared_source_windows_by_pair": shared_by_pair,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Assign graph windows and report per-window counts."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=project_root / "data/splits",
    )
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    windows_by_split: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        path = args.splits_dir / f"{split}.parquet"
        windows_by_split[split] = summarize_windows(
            path, split=split, window=args.window
        )
    report = validate_windows(windows_by_split, window=args.window)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
