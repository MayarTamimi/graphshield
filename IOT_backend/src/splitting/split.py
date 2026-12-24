"""Write leakage-safe train/validation/test parquet splits from cleaned flows."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .assign import (
    DEFAULT_EMBARGO,
    DEFAULT_VAL_FRACTION,
    TRAIN_NORMAL_FRACTION,
    VAL_NORMAL_FRACTION,
    assign_segments,
    load_manifest,
)
from .segments import _sql_literal, gap_to_seconds

SPLITS = ("train", "val", "test")


def _segments_frame(annotated: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        {
            "segment_id": item["segment_id"],
            "source_file": item["source_file"],
            "type": item["type"],
            "t_start": pd.Timestamp(item["t_start"]),
            "t_end": pd.Timestamp(item["t_end"]),
            "tier": item["tier"],
            "val_fraction": float(item["val_fraction"]),
            "is_normal": bool(item["label"] == 0),
        }
        for item in annotated
    ]
    return pd.DataFrame(rows)


def _assigned_sql(parquet: Path, val_fraction: float) -> str:
    """Row-level split assignment: campaign tiers, val carve, and normal time split."""
    return f"""
    WITH flows AS (
        SELECT *, CAST(row_number() OVER () AS BIGINT) AS flow_id
        FROM read_parquet({_sql_literal(parquet)})
    ),
    matched AS (
        SELECT f.*, s.segment_id, s.tier, s.is_normal, s.val_fraction
        FROM flows f
        JOIN segments_table s
          ON f.source_file = s.source_file AND f."type" = s."type"
         AND f.ts >= s.t_start AND f.ts <= s.t_end
    ),
    attack_ranked AS (
        SELECT flow_id,
               percent_rank() OVER (PARTITION BY segment_id ORDER BY ts) AS pr,
               tier, val_fraction
        FROM matched
        WHERE NOT is_normal
    ),
    normal_ranked AS (
        SELECT flow_id,
               percent_rank() OVER (PARTITION BY source_file ORDER BY ts) AS pr
        FROM matched
        WHERE is_normal
    ),
    row_split AS (
        SELECT m.flow_id,
               CASE
                   WHEN m.is_normal THEN
                       CASE
                           WHEN nr.pr < {TRAIN_NORMAL_FRACTION!r} THEN 'train'
                           WHEN nr.pr < {VAL_NORMAL_FRACTION!r} THEN 'val'
                           ELSE 'test'
                       END
                   WHEN m.tier = 'test' THEN 'test'
                   WHEN ar.pr >= (1 - ar.val_fraction) THEN 'val'
                   ELSE 'train'
               END AS "split"
        FROM matched m
        LEFT JOIN normal_ranked nr USING (flow_id)
        LEFT JOIN attack_ranked ar USING (flow_id)
    )
    SELECT m.*, rs."split"
    FROM matched m
    JOIN row_split rs USING (flow_id)
    """


def run_split(
    parquet_path: str | Path,
    manifest: str | Path | dict[str, Any],
    output_dir: str | Path,
    *,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    embargo: str = DEFAULT_EMBARGO,
) -> dict[str, Any]:
    parquet = Path(parquet_path)
    if not parquet.is_file():
        raise FileNotFoundError(f"Parquet file was not found: {parquet}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    manifest_data = load_manifest(manifest)
    annotated = assign_segments(manifest_data, val_fraction=val_fraction)
    segments = _segments_frame(annotated)
    embargo_seconds = gap_to_seconds(embargo)

    connection = duckdb.connect()
    try:
        connection.execute("SET TimeZone = 'UTC'")
        connection.register("segments_table", segments)
        with tempfile.TemporaryDirectory(prefix="graphshield_split_") as temporary_dir:
            temporary = Path(temporary_dir)
            assigned_path = temporary / "assigned.parquet"
            clean_path = temporary / "clean.parquet"

            connection.execute(
                f"COPY ({_assigned_sql(parquet, val_fraction)}) "
                f"TO {_sql_literal(assigned_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )

            total_rows = int(
                connection.execute(
                    f"SELECT count(*) FROM read_parquet({_sql_literal(assigned_path)})"
                ).fetchone()[0]
            )

            connection.execute(
                "CREATE TEMP TABLE embargoed AS "
                "WITH ordered AS ("
                "  SELECT flow_id, source_file, \"type\", ts, \"split\","
                "         lag(\"split\")  OVER w AS prev_split,"
                "         lag(ts)        OVER w AS prev_ts,"
                "         lead(\"split\") OVER w AS next_split,"
                "         lead(ts)       OVER w AS next_ts"
                f"  FROM read_parquet({_sql_literal(assigned_path)})"
                "  WINDOW w AS (PARTITION BY source_file, \"type\" ORDER BY ts)"
                ") "
                "SELECT flow_id FROM ordered "
                "WHERE (prev_split IS NOT NULL AND prev_split <> \"split\" "
                f"       AND date_diff('second', prev_ts, ts) <= {embargo_seconds}) "
                "   OR (next_split IS NOT NULL AND next_split <> \"split\" "
                f"       AND date_diff('second', ts, next_ts) <= {embargo_seconds})"
            )
            embargoed_rows = int(
                connection.execute("SELECT count(*) FROM embargoed").fetchone()[0]
            )

            connection.execute(
                "COPY ("
                f"  SELECT a.* FROM read_parquet({_sql_literal(assigned_path)}) a"
                "   LEFT JOIN embargoed e ON a.flow_id = e.flow_id"
                "   WHERE e.flow_id IS NULL"
                f") TO {_sql_literal(clean_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )

            helpers = "flow_id, segment_id, tier, is_normal, val_fraction, \"split\""
            for split in SPLITS:
                destination = output / f"{split}.parquet"
                connection.execute(
                    "COPY ("
                    f"  SELECT * EXCLUDE ({helpers})"
                    f"  FROM read_parquet({_sql_literal(clean_path)})"
                    f"  WHERE \"split\" = '{split}'"
                    f") TO {_sql_literal(destination)} (FORMAT PARQUET, COMPRESSION ZSTD)"
                )

            counts = connection.execute(
                "SELECT \"split\", \"type\", label, count(*) AS n "
                f"FROM read_parquet({_sql_literal(clean_path)}) "
                "GROUP BY 1, 2, 3 ORDER BY 1, 2"
            ).fetchdf()
    finally:
        connection.close()

    report = _build_report(
        parquet=parquet,
        output=output,
        annotated=annotated,
        counts=counts,
        total_rows=total_rows,
        embargoed_rows=embargoed_rows,
        manifest=manifest_data,
        val_fraction=val_fraction,
        embargo=embargo,
    )
    (output / "split_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def _build_report(
    *,
    parquet: Path,
    output: Path,
    annotated: list[dict[str, Any]],
    counts: pd.DataFrame,
    total_rows: int,
    embargoed_rows: int,
    manifest: dict[str, Any],
    val_fraction: float,
    embargo: str,
) -> dict[str, Any]:
    splits: dict[str, dict[str, Any]] = {
        split: {"rows": 0, "labels": {}, "types": {}} for split in SPLITS
    }
    for row in counts.itertuples(index=False):
        entry = splits[row.split]
        entry["rows"] += int(row.n)
        entry["labels"][str(int(row.label))] = entry["labels"].get(str(int(row.label)), 0) + int(row.n)
        entry["types"][row.type] = entry["types"].get(row.type, 0) + int(row.n)

    attack_types = sorted({item["type"] for item in annotated if item["label"] == 1})
    trainable_types = sorted(
        {item["type"] for item in annotated if item["tier"] == "train"}
    )
    normal_present = all(splits[s]["types"].get("normal", 0) > 0 for s in SPLITS)
    tier_files = _files_by_tier(annotated)
    test_disjoint_from_train = all(
        files.get("test", set()).isdisjoint(files.get("train", set()))
        for files in tier_files.values()
    )
    checks = {
        "all_flows_assigned": total_rows == int(manifest.get("total_rows", total_rows)),
        "row_conservation": total_rows == sum(splits[s]["rows"] for s in SPLITS) + embargoed_rows,
        "normal_in_every_split": normal_present,
        "every_attack_type_in_test": set(attack_types) <= set(splits["test"]["types"]),
        "trainable_types_in_train": set(trainable_types) <= set(splits["train"]["types"]),
        "trainable_types_in_val": set(trainable_types) <= set(splits["val"]["types"]),
        "no_attack_segment_in_multiple_tiers": _no_attack_segment_overlap(annotated),
        "test_campaigns_disjoint_from_train": test_disjoint_from_train,
    }

    return {
        "source": str(parquet),
        "output_dir": str(output),
        "gap_threshold": manifest.get("gap_threshold"),
        "val_fraction": val_fraction,
        "embargo": embargo,
        "validation_note": (
            "val is carved from the time tail of each train attack campaign and is "
            "for tuning only; the test split is campaign-independent."
        ),
        "normal_fractions": {
            "train": TRAIN_NORMAL_FRACTION,
            "val": round(VAL_NORMAL_FRACTION - TRAIN_NORMAL_FRACTION, 4),
            "test": round(1 - VAL_NORMAL_FRACTION, 4),
        },
        "total_rows": total_rows,
        "embargo_dropped_rows": embargoed_rows,
        "final_rows": total_rows - embargoed_rows,
        "splits": splits,
        "attack_types": attack_types,
        "trainable_types": trainable_types,
        "val_carved_from_train_campaigns": trainable_types,
        "coverage_checks": checks,
        "all_checks_passed": all(checks.values()),
        "segments": [
            {
                "segment_id": item["segment_id"],
                "source_file": item["source_file"],
                "type": item["type"],
                "label": item["label"],
                "tier": item["tier"],
                "val_fraction": item["val_fraction"],
                "reason": item["reason"],
            }
            for item in annotated
        ],
    }


def _no_attack_segment_overlap(annotated: list[dict[str, Any]]) -> bool:
    """Attack segments are atomic, so each must map to exactly one tier."""
    tiers: dict[str, set[str]] = {}
    for item in annotated:
        if item["label"] == 1:
            tiers.setdefault(item["segment_id"], set()).add(item["tier"])
    return all(len(values) == 1 for values in tiers.values())


def _files_by_tier(annotated: list[dict[str, Any]]) -> dict[str, dict[str, set[str]]]:
    """Map attack type -> tier -> set of source files (val shares train files)."""
    files: dict[str, dict[str, set[str]]] = {}
    for item in annotated:
        if item["label"] != 1:
            continue
        by_tier = files.setdefault(item["type"], {})
        by_tier.setdefault(item["tier"], set()).add(item["source_file"])
        if item["tier"] == "train":
            by_tier.setdefault("val", set()).add(item["source_file"])
    return files


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Write leakage-safe train/validation/test parquet splits."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data/processed/flows_clean.parquet",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / "data/splits/split_manifest.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=project_root / "data/splits"
    )
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--embargo", default=DEFAULT_EMBARGO)
    args = parser.parse_args()

    report = run_split(
        args.input,
        args.manifest,
        args.output_dir,
        val_fraction=args.val_fraction,
        embargo=args.embargo,
    )
    print(
        json.dumps(
            {
                "splits": {
                    name: {
                        "rows": details["rows"],
                        "types": details["types"],
                    }
                    for name, details in report["splits"].items()
                },
                "embargo_dropped_rows": report["embargo_dropped_rows"],
                "final_rows": report["final_rows"],
                "all_checks_passed": report["all_checks_passed"],
                "output_dir": report["output_dir"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
