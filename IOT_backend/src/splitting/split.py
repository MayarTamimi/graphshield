"""Write leakage-safe window-level train/validation/test parquet splits.

Each complete ``(source_file, UTC window)`` window is assigned wholly to one
split. Attack campaigns (same-type segments merged across touching/overlapping
capture files) are assigned atomically, normal-only windows are time-partitioned
per file with gap windows dropped, and non-test windows within the configured
gap of any test window are dropped.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from graph.windows import window_to_seconds

from .assign import (
    DEFAULT_BRIDGE_GAP,
    DEFAULT_VAL_FRACTION,
    TRAIN_NORMAL_FRACTION,
    VAL_NORMAL_FRACTION,
    assign_campaigns,
    load_manifest,
    merge_campaigns,
)
from .segments import _sql_literal, gap_to_seconds

SPLITS = ("train", "val", "test")
DEFAULT_WINDOW = "1h"
DEFAULT_SPLIT_GAP = "1 hour"
_DROP_REASON_BASELINE_GAP = "gap between baseline normal blocks"
_DROP_REASON_TEST_GUARD = "gap guard: within gap of test window"


def _epoch_seconds(timestamp: Any) -> int:
    return int(pd.Timestamp(timestamp).timestamp())


def _interval_gap_seconds(
    a_start: Any, a_end: Any, b_start: Any, b_end: Any
) -> float:
    if a_end <= b_start:
        return (b_start - a_end).total_seconds()
    if b_end <= a_start:
        return (a_start - b_end).total_seconds()
    return -1.0


def _window_table(
    connection: duckdb.DuckDBPyConnection, parquet: Path, window_seconds: int
) -> pd.DataFrame:
    return connection.execute(
        f"""
        SELECT source_file,
               to_timestamp(floor(epoch(ts) / ?) * ?) AS window_start,
               CAST(count(*) AS BIGINT) AS flow_count,
               CAST(coalesce(sum(CASE WHEN label = 1 THEN 1 ELSE 0 END), 0) AS BIGINT)
                   AS attack_flow_count
        FROM read_parquet({_sql_literal(parquet)})
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
        [window_seconds, window_seconds],
    ).fetchdf()


def plan_window_split(
    windows: pd.DataFrame,
    campaigns: list[dict[str, Any]],
    *,
    window_seconds: int,
    gap_seconds: int,
    val_fraction: float = DEFAULT_VAL_FRACTION,
) -> dict[str, Any]:
    """Assign every window to a split (or DROP) and return diagnostics."""
    work = windows.copy().reset_index(drop=True)
    work["window_start"] = pd.to_datetime(work["window_start"], utc=True)
    work["window_end"] = work["window_start"] + pd.Timedelta(seconds=window_seconds)
    work["flow_count"] = work["flow_count"].astype("int64")
    work["attack_flow_count"] = work["attack_flow_count"].astype("int64")

    campaign_list = [dict(item) for item in campaigns]
    campaign_windows: dict[str, list[int]] = {
        item["campaign_id"]: [] for item in campaign_list
    }
    window_campaigns: dict[int, list[dict[str, Any]]] = {
        index: [] for index in work.index
    }
    for index, row in work.iterrows():
        for campaign in campaign_list:
            if row["source_file"] not in campaign["source_files"]:
                continue
            campaign_start = pd.Timestamp(campaign["t_start"])
            campaign_end = pd.Timestamp(campaign["t_end"])
            if (
                row["window_start"] < campaign_end
                and row["window_end"] > campaign_start
            ):
                campaign_windows[campaign["campaign_id"]].append(index)
                window_campaigns[index].append(campaign)

    missing_campaign = [
        index
        for index in work.index
        if work.at[index, "attack_flow_count"] > 0 and not window_campaigns[index]
    ]
    if missing_campaign:
        examples = [
            (
                work.at[index, "source_file"],
                work.at[index, "window_start"].isoformat(),
            )
            for index in missing_campaign[:5]
        ]
        raise ValueError(
            f"{len(missing_campaign)} attack window(s) do not overlap any merged "
            f"campaign: {examples}"
        )

    assignment: dict[int, str | None] = {}
    for index in work.index:
        matched = window_campaigns[index]
        if not matched:
            assignment[index] = None
            continue
        tiers = {item["tier"] for item in matched}
        if len(tiers) > 1:
            raise ValueError(
                "Window "
                f"{work.at[index, 'source_file']} "
                f"{work.at[index, 'window_start'].isoformat()} overlaps campaigns "
                f"in multiple tiers: "
                f"{[(item['campaign_id'], item['tier']) for item in matched]}"
            )
        assignment[index] = next(iter(tiers))

    for campaign in campaign_list:
        indexes = sorted(
            campaign_windows[campaign["campaign_id"]],
            key=lambda index: (
                work.at[index, "window_start"],
                work.at[index, "source_file"],
            ),
        )
        val_windows = 0
        if campaign["tier"] == "train" and len(indexes) > 1:
            fraction = float(campaign.get("val_fraction", val_fraction))
            if fraction > 0.0:
                val_windows = min(len(indexes) - 1, math.ceil(fraction * len(indexes)))
        for index in indexes[len(indexes) - val_windows :]:
            assignment[index] = "val"
        campaign["val_windows"] = val_windows

    gap_windows = (
        math.ceil(gap_seconds / window_seconds) if gap_seconds > 0 else 0
    )
    normal_by_file: dict[str, list[int]] = defaultdict(list)
    for index in work.index:
        if not window_campaigns[index]:
            normal_by_file[str(work.at[index, "source_file"])].append(index)

    drop_reason: dict[int, str] = {}
    for source_file, indexes in sorted(normal_by_file.items()):
        indexes.sort(
            key=lambda index: (
                work.at[index, "window_start"],
                work.at[index, "source_file"],
            )
        )
        count = len(indexes)
        minimum_required = 3 + 2 * gap_windows
        if count < minimum_required:
            for index in indexes:
                assignment[index] = "train"
            continue

        train_count = max(1, int(math.floor(TRAIN_NORMAL_FRACTION * count)))
        val_cut = int(math.floor(VAL_NORMAL_FRACTION * count))
        val_count = max(1, val_cut - train_count)
        while train_count + val_count + 2 * gap_windows > count - 1:
            if val_count > 1:
                val_count -= 1
            elif train_count > 1:
                train_count -= 1
            else:
                break
        if train_count + val_count + 2 * gap_windows > count - 1:
            for index in indexes:
                assignment[index] = "train"
            continue

        position = 0
        for split_name, split_count in (("train", train_count), ("val", val_count)):
            for index in indexes[position : position + split_count]:
                assignment[index] = split_name
            position += split_count
            for index in indexes[position : position + gap_windows]:
                assignment[index] = "DROP"
                drop_reason[index] = _DROP_REASON_BASELINE_GAP
            position += gap_windows
        for index in indexes[position:]:
            assignment[index] = "test"

    test_indexes = [
        index for index in work.index if assignment.get(index) == "test"
    ]
    for index in work.index:
        if assignment.get(index) not in ("train", "val"):
            continue
        for test_index in test_indexes:
            gap = _interval_gap_seconds(
                work.at[index, "window_start"],
                work.at[index, "window_end"],
                work.at[test_index, "window_start"],
                work.at[test_index, "window_end"],
            )
            if gap < gap_seconds:
                assignment[index] = "DROP"
                drop_reason[index] = _DROP_REASON_TEST_GUARD
                break

    for index in work.index:
        if assignment.get(index) is None:
            assignment[index] = "DROP"
            drop_reason.setdefault(index, "unassigned window")

    work["split"] = [assignment[index] for index in work.index]
    work["drop_reason"] = [drop_reason.get(index, "") for index in work.index]

    campaign_reports: list[dict[str, Any]] = []
    for campaign in campaign_list:
        indexes = campaign_windows[campaign["campaign_id"]]
        counts = Counter(assignment[index] for index in indexes)
        report = {
            **campaign,
            "window_count": len(indexes),
            "window_counts": {
                name: int(counts[name])
                for name in (*SPLITS, "DROP")
                if counts.get(name, 0) > 0
            },
        }
        campaign_reports.append(report)

    return {
        "windows": work,
        "campaigns": campaign_reports,
        "gap_windows": gap_windows,
    }


def _min_gap_seconds(
    windows: pd.DataFrame, split_a: str, split_b: str
) -> float | None:
    first = windows[windows["split"] == split_a]
    second = windows[windows["split"] == split_b]
    if first.empty or second.empty:
        return None
    best: float | None = None
    for a in first.itertuples(index=False):
        for b in second.itertuples(index=False):
            gap = _interval_gap_seconds(
                a.window_start, a.window_end, b.window_start, b.window_end
            )
            if best is None or gap < best:
                best = gap
    return best


def _window_assignments_json(windows: pd.DataFrame) -> list[dict[str, Any]]:
    ordered = windows.sort_values(
        ["window_start", "source_file"], kind="mergesort"
    )
    return [
        {
            "source_file": row.source_file,
            "window_start": row.window_start.isoformat(),
            "flow_count": int(row.flow_count),
            "attack_flow_count": int(row.attack_flow_count),
            "split": row.split,
            "drop_reason": row.drop_reason,
        }
        for row in ordered.itertuples(index=False)
    ]


def run_split(
    parquet_path: str | Path,
    manifest: str | Path | dict[str, Any],
    output_dir: str | Path,
    *,
    window: str = DEFAULT_WINDOW,
    gap: str = DEFAULT_SPLIT_GAP,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    bridge_gap: str = DEFAULT_BRIDGE_GAP,
) -> dict[str, Any]:
    parquet = Path(parquet_path)
    if not parquet.is_file():
        raise FileNotFoundError(f"Parquet file was not found: {parquet}")
    window_seconds = window_to_seconds(window)
    gap_seconds = gap_to_seconds(gap)
    bridge_seconds = gap_to_seconds(bridge_gap)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    manifest_data = load_manifest(manifest)
    campaigns = assign_campaigns(
        merge_campaigns(manifest_data["segments"], bridge_gap=bridge_gap),
        val_fraction=val_fraction,
    )

    connection = duckdb.connect()
    try:
        connection.execute("SET TimeZone = 'UTC'")
        source_rows = int(
            connection.execute(
                f"SELECT count(*) FROM read_parquet({_sql_literal(parquet)})"
            ).fetchone()[0]
        )
        windows = _window_table(connection, parquet, window_seconds)
        planned = plan_window_split(
            windows,
            campaigns,
            window_seconds=window_seconds,
            gap_seconds=gap_seconds,
            val_fraction=val_fraction,
        )
        work = planned["windows"]

        assignment = work[["source_file", "window_start", "split"]].copy()
        assignment["window_epoch"] = assignment["window_start"].map(_epoch_seconds)
        assignment = assignment[assignment["split"] != "DROP"][
            ["source_file", "window_epoch", "split"]
        ]
        connection.register("window_assignment", assignment)

        for split in SPLITS:
            destination = output / f"{split}.parquet"
            connection.execute(
                "COPY ("
                "  WITH flow_windows AS ("
                "    SELECT *, CAST(floor(epoch(ts) / "
                f"      {window_seconds}) * {window_seconds} AS BIGINT) AS _window_epoch"
                f"    FROM read_parquet({_sql_literal(parquet)})"
                "  )"
                "  SELECT f.* EXCLUDE (_window_epoch)"
                "  FROM flow_windows f"
                "  JOIN window_assignment a"
                "    ON f.source_file = a.source_file"
                "   AND f._window_epoch = a.window_epoch"
                f"  WHERE a.\"split\" = '{split}'"
                f") TO {_sql_literal(destination)} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )

        window_parts = [
            (
                f"SELECT '{split}' AS \"split\", source_file, "
                f"to_timestamp(floor(epoch(ts) / {window_seconds}) * "
                f"{window_seconds}) AS window_start, "
                "CAST(count(*) AS BIGINT) AS flow_count, "
                "CAST(coalesce(sum(CASE WHEN label = 1 THEN 1 ELSE 0 END), 0) "
                "AS BIGINT) AS attack_flow_count "
                f"FROM read_parquet({_sql_literal(output / f'{split}.parquet')}) "
                "GROUP BY 1, 2, 3"
            )
            for split in SPLITS
        ]
        out_windows = connection.execute(" UNION ALL ".join(window_parts)).fetchdf()

        type_parts = [
            (
                f"SELECT '{split}' AS \"split\", \"type\", label, "
                "CAST(count(*) AS BIGINT) AS n "
                f"FROM read_parquet({_sql_literal(output / f'{split}.parquet')}) "
                "GROUP BY 1, 2, 3"
            )
            for split in SPLITS
        ]
        type_counts = connection.execute(" UNION ALL ".join(type_parts)).fetchdf()
    finally:
        connection.close()

    report = _build_report(
        parquet=parquet,
        output=output,
        manifest=manifest_data,
        campaigns=planned["campaigns"],
        windows=work,
        out_windows=out_windows,
        type_counts=type_counts,
        source_rows=source_rows,
        window=window,
        window_seconds=window_seconds,
        gap=gap,
        gap_seconds=gap_seconds,
        bridge_gap=bridge_gap,
        bridge_seconds=bridge_seconds,
        val_fraction=val_fraction,
        gap_windows=planned["gap_windows"],
    )
    (output / "split_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def _build_report(
    *,
    parquet: Path,
    output: Path,
    manifest: dict[str, Any],
    campaigns: list[dict[str, Any]],
    windows: pd.DataFrame,
    out_windows: pd.DataFrame,
    type_counts: pd.DataFrame,
    source_rows: int,
    window: str,
    window_seconds: int,
    gap: str,
    gap_seconds: int,
    bridge_gap: str,
    bridge_seconds: int,
    val_fraction: float,
    gap_windows: int,
) -> dict[str, Any]:
    splits: dict[str, dict[str, Any]] = {
        split: {
            "rows": 0,
            "labels": {},
            "types": {},
            "windows": 0,
            "attack_windows": 0,
            "normal_only_windows": 0,
            "mixed_class_windows": 0,
        }
        for split in SPLITS
    }
    for row in type_counts.itertuples(index=False):
        entry = splits[row.split]
        label_key = str(int(row.label))
        entry["rows"] += int(row.n)
        entry["labels"][label_key] = entry["labels"].get(label_key, 0) + int(row.n)
        entry["types"][row.type] = entry["types"].get(row.type, 0) + int(row.n)

    out_windows = out_windows.copy()
    out_windows["window_start"] = pd.to_datetime(out_windows["window_start"], utc=True)
    for row in out_windows.itertuples(index=False):
        entry = splits[row.split]
        flow_count = int(row.flow_count)
        attack_count = int(row.attack_flow_count)
        entry["windows"] += 1
        if attack_count > 0:
            entry["attack_windows"] += 1
        else:
            entry["normal_only_windows"] += 1
        if 0 < attack_count < flow_count:
            entry["mixed_class_windows"] += 1

    assigned_mask = windows["split"] != "DROP"
    dropped = windows[~assigned_mask]
    assigned_windows = windows[assigned_mask]
    assigned_rows = int(assigned_windows["flow_count"].sum())
    dropped_rows = int(dropped["flow_count"].sum())
    dropped_attack_flows = int(dropped["attack_flow_count"].sum())
    output_rows = sum(splits[split]["rows"] for split in SPLITS)

    assigned_epoch = assigned_windows.assign(
        window_epoch=assigned_windows["window_start"].map(_epoch_seconds)
    )[["source_file", "window_epoch", "split", "flow_count"]]
    actual_epoch = out_windows.assign(
        window_epoch=out_windows["window_start"].map(_epoch_seconds)
    )[["source_file", "window_epoch", "split", "flow_count"]]
    joined = assigned_epoch.merge(
        actual_epoch,
        on=["source_file", "window_epoch"],
        how="outer",
        suffixes=("_planned", "_actual"),
        indicator=True,
    )
    complete_windows = bool(
        len(assigned_epoch) == len(actual_epoch) == len(joined)
        and (joined["_merge"] == "both").all()
        and (joined["flow_count_planned"] == joined["flow_count_actual"]).all()
        and (joined["split_planned"] == joined["split_actual"]).all()
    )
    single_split_per_window = bool(
        not out_windows.duplicated(subset=["source_file", "window_start"]).any()
    )

    min_gaps = {
        "train_test_seconds": _min_gap_seconds(windows, "train", "test"),
        "val_test_seconds": _min_gap_seconds(windows, "val", "test"),
        "train_val_seconds": _min_gap_seconds(windows, "train", "val"),
    }

    attack_types = sorted({item["type"] for item in campaigns})
    trainable_types = sorted(
        {item["type"] for item in campaigns if item["tier"] == "train"}
    )
    campaign_splits: dict[str, set[str]] = {}
    for campaign in campaigns:
        kept = {
            name
            for name, count in campaign["window_counts"].items()
            if name != "DROP" and count > 0
        }
        campaign_splits[campaign["campaign_id"]] = kept

    no_campaign_shared_with_test = all(
        len(kept) == 1 if "test" in kept else True
        for kept in campaign_splits.values()
    )
    continuous_cross_file_single_split = all(
        len(campaign_splits[item["campaign_id"]]) == 1
        for item in campaigns
        if item["is_cross_file"]
    )
    campaign_tiers_respected = True
    for campaign in campaigns:
        kept = campaign_splits[campaign["campaign_id"]]
        tier = campaign["tier"]
        if tier == "test" and kept - {"test"}:
            campaign_tiers_respected = False
        if tier == "val" and kept - {"val"}:
            campaign_tiers_respected = False
        if tier == "train" and (kept - {"train", "val"} or "train" not in kept):
            campaign_tiers_respected = False

    checks = {
        "all_flows_assigned": source_rows
        == int(manifest.get("total_rows", source_rows)),
        "all_windows_partitioned": (
            int(assigned_mask.sum()) + len(dropped) == len(windows)
        ),
        "row_conservation": source_rows == output_rows + dropped_rows,
        "output_rows_match_assigned_windows": output_rows == assigned_rows,
        "complete_windows": complete_windows,
        "single_split_per_window": single_split_per_window,
        "all_campaigns_have_windows": all(
            item["window_count"] > 0 for item in campaigns
        ),
        "no_campaign_shared_with_test": no_campaign_shared_with_test,
        "continuous_cross_file_campaigns_single_split": (
            continuous_cross_file_single_split
        ),
        "campaign_tiers_respected": campaign_tiers_respected,
        "train_test_window_gap": (
            min_gaps["train_test_seconds"] is not None
            and min_gaps["train_test_seconds"] >= gap_seconds
        ),
        "val_test_window_gap": (
            min_gaps["val_test_seconds"] is not None
            and min_gaps["val_test_seconds"] >= gap_seconds
        ),
        "every_split_has_windows": all(
            splits[split]["windows"] > 0 for split in SPLITS
        ),
        "normal_and_attack_in_every_split": all(
            splits[split]["labels"].get("0", 0) > 0
            and splits[split]["labels"].get("1", 0) > 0
            for split in SPLITS
        ),
        "every_attack_type_in_test": set(attack_types)
        <= set(splits["test"]["types"]),
        "trainable_types_in_train": set(trainable_types)
        <= set(splits["train"]["types"]),
        "trainable_types_in_val": set(trainable_types)
        <= set(splits["val"]["types"]),
    }

    dropped_records = [
        {
            "source_file": row.source_file,
            "window_start": row.window_start.isoformat(),
            "flow_count": int(row.flow_count),
            "attack_flow_count": int(row.attack_flow_count),
            "reason": row.drop_reason,
        }
        for row in dropped.sort_values(
            ["window_start", "source_file"], kind="mergesort"
        ).itertuples(index=False)
    ]

    return {
        "source": str(parquet),
        "output_dir": str(output),
        "gap_threshold": manifest.get("gap_threshold"),
        "manifest_total_segments": manifest.get("total_segments"),
        "window": window,
        "window_seconds": window_seconds,
        "gap": gap,
        "gap_seconds": gap_seconds,
        "bridge_gap": bridge_gap,
        "bridge_gap_seconds": bridge_seconds,
        "val_fraction": val_fraction,
        "gap_windows": gap_windows,
        "normal_fractions": {
            "train": TRAIN_NORMAL_FRACTION,
            "val": round(VAL_NORMAL_FRACTION - TRAIN_NORMAL_FRACTION, 4),
            "test": round(1 - VAL_NORMAL_FRACTION, 4),
        },
        "validation_note": (
            "Each complete (source_file, UTC window) window is assigned wholly to "
            "one split. Attack campaigns are merged across touching/overlapping "
            "files and kept in a single split; val is carved from the tail windows "
            "of train campaigns and is for tuning only; test windows are separated "
            "from train/val windows by at least the configured gap."
        ),
        "total_rows": source_rows,
        "total_windows": len(windows),
        "assigned_windows": int(assigned_mask.sum()),
        "dropped_windows_count": len(dropped),
        "dropped_rows": dropped_rows,
        "dropped_attack_flows": dropped_attack_flows,
        "final_rows": source_rows - dropped_rows,
        "splits": splits,
        "attack_types": attack_types,
        "trainable_types": trainable_types,
        "val_carved_from_train_campaigns": trainable_types,
        "min_gaps_seconds": min_gaps,
        "coverage_checks": checks,
        "all_checks_passed": all(checks.values()),
        "dropped_windows": dropped_records,
        "campaigns": campaigns,
        "window_assignments": _window_assignments_json(windows),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Write leakage-safe window-level train/validation/test parquet splits."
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
    parser.add_argument(
        "--window", default=DEFAULT_WINDOW, help="window length, e.g. '1h'"
    )
    parser.add_argument(
        "--gap", default=DEFAULT_SPLIT_GAP, help="gap between splits, e.g. '1 hour'"
    )
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--bridge-gap", default=DEFAULT_BRIDGE_GAP)
    args = parser.parse_args()

    report = run_split(
        args.input,
        args.manifest,
        args.output_dir,
        window=args.window,
        gap=args.gap,
        val_fraction=args.val_fraction,
        bridge_gap=args.bridge_gap,
    )
    print(
        json.dumps(
            {
                "splits": {
                    name: {
                        "rows": details["rows"],
                        "windows": details["windows"],
                        "attack_windows": details["attack_windows"],
                        "types": details["types"],
                    }
                    for name, details in report["splits"].items()
                },
                "total_windows": report["total_windows"],
                "dropped_windows_count": report["dropped_windows_count"],
                "dropped_rows": report["dropped_rows"],
                "final_rows": report["final_rows"],
                "min_gaps_seconds": report["min_gaps_seconds"],
                "all_checks_passed": report["all_checks_passed"],
                "output_dir": report["output_dir"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
