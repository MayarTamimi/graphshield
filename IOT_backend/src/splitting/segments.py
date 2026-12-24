"""Build leakage-safe campaign segments from cleaned TON_IoT flows.

A segment is a maximal contiguous burst of a single ``(source_file, type)``
pair. A silent gap longer than ``gap_threshold`` starts a new segment. Segments
are the atomic unit the train/validation/test split assigns, so one attack
campaign is never divided across sets (which would leak near-duplicate flows).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

DEFAULT_GAP = "6 hours"
_GAP_UNITS = {
    "second": 1,
    "seconds": 1,
    "minute": 60,
    "minutes": 60,
    "hour": 3600,
    "hours": 3600,
    "day": 86400,
    "days": 86400,
}


def _sql_literal(value: str | Path) -> str:
    """Safely embed a path as a SQL string literal."""
    return "'" + str(value).replace("\\", "/").replace("'", "''") + "'"


def gap_to_seconds(text: str) -> int:
    """Convert a value such as ``'6 hours'`` into seconds."""
    parts = str(text).strip().lower().split()
    if len(parts) != 2 or parts[1] not in _GAP_UNITS or not parts[0].isdigit():
        raise ValueError(f"gap_threshold must look like '6 hours', got {text!r}")
    return int(parts[0]) * _GAP_UNITS[parts[1]]


def _iso(value: object) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def build_segments(
    parquet_path: str | Path,
    *,
    gap_threshold: str = DEFAULT_GAP,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Group flows into contiguous campaign segments and return a manifest."""
    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(f"Parquet file was not found: {path}")
    threshold_seconds = gap_to_seconds(gap_threshold)

    connection = duckdb.connect()
    try:
        connection.execute("SET TimeZone = 'UTC'")
        # Boundaries are derived from *distinct* timestamps so that rows sharing
        # an identical ``ts`` can never be split across two segments, which makes
        # the result independent of row ordering (deterministic).
        query = f"""
        WITH distinct_ts AS (
            SELECT DISTINCT source_file, type, ts FROM read_parquet({_sql_literal(path)})
        ),
        ordered AS (
            SELECT source_file, type, ts,
                   date_diff(
                       'second',
                       lag(ts) OVER (PARTITION BY source_file, type ORDER BY ts),
                       ts
                   ) AS gap_seconds
            FROM distinct_ts
        ),
        numbered AS (
            SELECT source_file, type, ts,
                   CAST(sum(CASE WHEN gap_seconds IS NULL OR gap_seconds > ? THEN 1 ELSE 0 END)
                       OVER (
                           PARTITION BY source_file, type ORDER BY ts
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) AS BIGINT) AS segment_number
            FROM ordered
        )
        SELECT n.source_file, n.type, n.segment_number,
               min(f.ts) AS t_start, max(f.ts) AS t_end, CAST(count(*) AS BIGINT) AS n_rows
        FROM read_parquet({_sql_literal(path)}) f
        JOIN numbered n
          ON f.source_file = n.source_file AND f.type = n.type AND f.ts = n.ts
        GROUP BY n.source_file, n.type, n.segment_number
        ORDER BY n.source_file, n.type, t_start
        """
        frame: pd.DataFrame = connection.execute(query, [threshold_seconds]).fetchdf()
    finally:
        connection.close()

    stems = frame["source_file"].str.replace(r"\.csv$", "", regex=True)
    frame["label"] = (frame["type"].str.strip().str.lower() != "normal").astype("int64")
    frame["segment_id"] = (
        stems + ":" + frame["type"] + ":" + frame["segment_number"].astype(str)
    )

    segments = [
        {
            "segment_id": row.segment_id,
            "source_file": row.source_file,
            "type": row.type,
            "label": int(row.label),
            "t_start": _iso(row.t_start),
            "t_end": _iso(row.t_end),
            "n_rows": int(row.n_rows),
        }
        for row in frame.itertuples(index=False)
    ]
    manifest: dict[str, Any] = {
        "gap_threshold": gap_threshold,
        "gap_threshold_seconds": threshold_seconds,
        "source": str(path),
        "total_segments": len(segments),
        "total_rows": int(frame["n_rows"].sum()),
        "segments": segments,
    }
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build leakage-safe campaign segments from cleaned flows."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data/processed/flows_clean.parquet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "data/splits/split_manifest.json",
    )
    parser.add_argument("--gap", default=DEFAULT_GAP, help="e.g. '6 hours'")
    args = parser.parse_args()

    manifest = build_segments(
        args.input, gap_threshold=args.gap, output_path=args.output
    )
    print(
        json.dumps(
            {
                "gap_threshold": manifest["gap_threshold"],
                "total_segments": manifest["total_segments"],
                "total_rows": manifest["total_rows"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
