"""Aggregate TON_IoT flows into directed per-window edges with DuckDB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .schema import (
    DEFAULT_WINDOW,
    EDGE_CATEGORICAL_FEATURES,
    EDGE_FEATURE_COLUMNS,
    EDGE_NUMERIC_FEATURES,
    EDGE_TARGET_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    SERVICE_MISSING_TOKEN,
    SOURCE_FILE_COLUMN,
    SPLITS,
    WINDOW_KEY_COLUMN,
    WINDOW_START_COLUMN,
    WINDOW_START_FORMAT,
    is_excluded_ip,
)
from .windows import window_to_seconds

EDGE_COLUMNS = (
    "split",
    SOURCE_FILE_COLUMN,
    WINDOW_START_COLUMN,
    "window_start_iso",
    WINDOW_KEY_COLUMN,
    "src_ip",
    "dst_ip",
    *EDGE_NUMERIC_FEATURES,
    *EDGE_CATEGORICAL_FEATURES,
    *EDGE_TARGET_COLUMNS,
)


def _sql_literal(value: str | Path) -> str:
    return "'" + str(value).replace("\\", "/").replace("'", "''") + "'"


def _aggregate_query(path: Path) -> str:
    return f"""
    WITH windowed AS (
        SELECT source_file,
               to_timestamp(floor(epoch(ts) / ?) * ?) AS window_start,
               src_ip,
               dst_ip,
               coalesce(proto, '{SERVICE_MISSING_TOKEN}') AS proto,
               coalesce(conn_state, '{SERVICE_MISSING_TOKEN}') AS conn_state,
               coalesce(service, '{SERVICE_MISSING_TOKEN}') AS service,
               duration,
               src_bytes,
               dst_bytes,
               missed_bytes,
               src_pkts,
               dst_pkts,
               label,
               type
        FROM read_parquet({_sql_literal(path)})
    )
    SELECT source_file,
           window_start,
           src_ip,
           dst_ip,
           CAST(count(*) AS BIGINT) AS flow_count,
           CAST(coalesce(sum(src_bytes), 0) AS DOUBLE) AS src_bytes_sum,
           CAST(coalesce(avg(src_bytes), 0) AS DOUBLE) AS src_bytes_mean,
           CAST(coalesce(sum(dst_bytes), 0) AS DOUBLE) AS dst_bytes_sum,
           CAST(coalesce(avg(dst_bytes), 0) AS DOUBLE) AS dst_bytes_mean,
           CAST(coalesce(sum(src_pkts), 0) AS DOUBLE) AS src_pkts_sum,
           CAST(coalesce(avg(src_pkts), 0) AS DOUBLE) AS src_pkts_mean,
           CAST(coalesce(sum(dst_pkts), 0) AS DOUBLE) AS dst_pkts_sum,
           CAST(coalesce(avg(dst_pkts), 0) AS DOUBLE) AS dst_pkts_mean,
           CAST(coalesce(sum(missed_bytes), 0) AS DOUBLE) AS missed_bytes_sum,
           CAST(coalesce(avg(duration), 0) AS DOUBLE) AS duration_mean,
           CAST(coalesce(max(duration), 0) AS DOUBLE) AS duration_max,
           mode(proto) AS proto,
           mode(conn_state) AS conn_state,
           mode(service) AS service,
           max(label) AS edge_label,
           mode(type) FILTER (WHERE label = 1) AS edge_attack_type,
           CAST(count(*) FILTER (WHERE label = 1) AS BIGINT) AS attack_flow_count
    FROM windowed
    GROUP BY source_file, window_start, src_ip, dst_ip
    """


def aggregate_edges(
    parquet_path: str | Path,
    *,
    split: str,
    window: str = DEFAULT_WINDOW,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate one split's flows into directed window edges and return stats."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split parquet was not found: {path}")
    window_seconds = window_to_seconds(window)

    connection = duckdb.connect()
    try:
        connection.execute("SET TimeZone = 'UTC'")
        frame: pd.DataFrame = connection.execute(
            _aggregate_query(path), [window_seconds, window_seconds]
        ).fetchdf()
    finally:
        connection.close()

    frame[WINDOW_START_COLUMN] = pd.to_datetime(frame[WINDOW_START_COLUMN], utc=True)
    frame["window_start_iso"] = (
        frame[WINDOW_START_COLUMN]
        .dt.tz_convert("UTC")
        .dt.strftime(WINDOW_START_FORMAT)
    )
    frame[WINDOW_KEY_COLUMN] = (
        split
        + ":"
        + frame[SOURCE_FILE_COLUMN].astype("string")
        + ":"
        + frame["window_start_iso"]
    )

    input_flows = int(frame["flow_count"].sum())
    unique_ips = pd.unique(
        pd.concat([frame["src_ip"], frame["dst_ip"]], ignore_index=True)
    )
    excluded_map = {ip: is_excluded_ip(str(ip)) for ip in unique_ips}
    excluded_mask = frame["src_ip"].map(excluded_map) | frame["dst_ip"].map(
        excluded_map
    )
    dropped_excluded_edges = int(excluded_mask.sum())
    dropped_excluded_flows = int(
        frame.loc[excluded_mask, "flow_count"].sum()
    )
    remaining = frame.loc[~excluded_mask]
    self_mask = remaining["src_ip"] == remaining["dst_ip"]
    dropped_self_loop_edges = int(self_mask.sum())
    dropped_self_loop_flows = int(remaining.loc[self_mask, "flow_count"].sum())
    kept = remaining.loc[~self_mask].copy()

    numeric_columns = list(EDGE_NUMERIC_FEATURES)
    kept[numeric_columns] = kept[numeric_columns].fillna(0.0)
    for column in EDGE_CATEGORICAL_FEATURES:
        kept[column] = kept[column].fillna(SERVICE_MISSING_TOKEN).astype("string")
    kept["split"] = split
    if "edge_attack_type" in kept.columns:
        kept["edge_attack_type"] = kept["edge_attack_type"].astype("string")
    kept["edge_label"] = kept["edge_label"].astype("int64")
    kept["attack_flow_count"] = kept["attack_flow_count"].astype("int64")
    kept = kept.sort_values(
        [WINDOW_START_COLUMN, "source_file", "src_ip", "dst_ip"]
    ).reset_index(drop=True)
    kept = kept[list(EDGE_COLUMNS)]

    stats = {
        "input_flows": input_flows,
        "kept_flows": int(kept["flow_count"].sum()),
        "kept_edges": int(len(kept)),
        "windows": int(kept[WINDOW_KEY_COLUMN].nunique()),
        "dropped_excluded_edges": dropped_excluded_edges,
        "dropped_excluded_flows": dropped_excluded_flows,
        "dropped_self_loop_edges": dropped_self_loop_edges,
        "dropped_self_loop_flows": dropped_self_loop_flows,
    }
    return kept, stats


def _edge_checks(
    frame: pd.DataFrame,
    stats: dict[str, Any],
    *,
    split: str,
    window_seconds: int,
) -> dict[str, bool]:
    expected_keys = (
        split
        + ":"
        + frame[SOURCE_FILE_COLUMN].astype("string")
        + ":"
        + frame["window_start_iso"]
    )
    epochs = (
        frame[WINDOW_START_COLUMN] - pd.Timestamp("1970-01-01", tz="UTC")
    ) // pd.Timedelta(seconds=1)
    kept_ips = pd.unique(
        pd.concat([frame["src_ip"], frame["dst_ip"]], ignore_index=True)
    )
    checks = {
        "row_conservation": int(
            stats["kept_flows"]
            + stats["dropped_excluded_flows"]
            + stats["dropped_self_loop_flows"]
        )
        == int(stats["input_flows"]),
        "no_excluded_ips_remaining": not any(
            is_excluded_ip(str(ip)) for ip in kept_ips
        ),
        "no_self_loops": bool((frame["src_ip"] != frame["dst_ip"]).all()),
        "flow_count_positive": bool((frame["flow_count"] > 0).all()),
        "no_null_features": bool(
            frame[list(EDGE_FEATURE_COLUMNS)].notna().all().all()
        ),
        "no_labels_in_features": set(EDGE_FEATURE_COLUMNS).isdisjoint(
            FORBIDDEN_FEATURE_COLUMNS
        ),
        "window_keys_match_fields": bool(
            (frame[WINDOW_KEY_COLUMN] == expected_keys).all()
        ),
        "window_start_aligned": bool((epochs % window_seconds == 0).all()),
        "single_split": set(frame["split"]) <= {split},
    }
    return checks


def build_edge_table(
    parquet_path: str | Path,
    output_path: str | Path,
    *,
    split: str,
    window: str = DEFAULT_WINDOW,
) -> dict[str, Any]:
    """Build and write one split's aggregated edge table and return its report."""
    window_seconds = window_to_seconds(window)
    frame, stats = aggregate_edges(parquet_path, split=split, window=window)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(destination, index=False, compression="zstd")
    checks = _edge_checks(frame, stats, split=split, window_seconds=window_seconds)
    return {
        "split": split,
        "window": window,
        "source": str(parquet_path),
        "output": str(destination),
        **stats,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Aggregate split flows into per-window edge tables."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=project_root / "data/splits",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data/graphs/edge_tables",
    )
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    args = parser.parse_args()

    reports: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        reports[split] = build_edge_table(
            args.splits_dir / f"{split}.parquet",
            args.output_dir / f"{split}.parquet",
            split=split,
            window=args.window,
        )
    payload = {
        "window": args.window,
        "splits": reports,
        "all_checks_passed": all(
            report["all_checks_passed"] for report in reports.values()
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "edge_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "all_checks_passed": payload["all_checks_passed"],
                "splits": {
                    split: {
                        "edges": report["kept_edges"],
                        "windows": report["windows"],
                        "kept_flows": report["kept_flows"],
                        "dropped_excluded_flows": report["dropped_excluded_flows"],
                        "dropped_self_loop_flows": report["dropped_self_loop_flows"],
                    }
                    for split, report in reports.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
