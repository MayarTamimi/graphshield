"""Build per-window device node tables with features and suspicion labels.

``y=1`` means Suspicious. A device is Suspicious in a window when it is a
documented attacker that sent at least one attack flow, or when it sent at least
``LABEL_MIN_ATTACK_FLOWS`` attack flows that make up at least
``LABEL_MIN_ATTACK_SHARE`` of its outgoing flows. The second condition keeps
compromised devices (for example in backdoor attacks) while leaving victims that
only reply to an attacker as Normal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .schema import (
    DOCUMENTED_ATTACKERS,
    EDGE_CATEGORICAL_FEATURES,
    EDGE_NUMERIC_FEATURES,
    FLOW_LABEL_COLUMN,
    FORBIDDEN_FEATURE_COLUMNS,
    LABEL_MIN_ATTACK_FLOWS,
    LABEL_MIN_ATTACK_SHARE,
    NODE_FEATURES,
    NODE_LABEL_COLUMN,
    NODE_NUMERIC_FEATURES,
    SOURCE_FILE_COLUMN,
    SPLITS,
    WINDOW_KEY_COLUMN,
    WINDOW_START_COLUMN,
    is_excluded_ip,
    is_internal_ip,
)

NODE_TABLE_COLUMNS = (
    "split",
    SOURCE_FILE_COLUMN,
    WINDOW_START_COLUMN,
    "window_start_iso",
    WINDOW_KEY_COLUMN,
    "node_index",
    "ip",
    *NODE_FEATURES,
    NODE_LABEL_COLUMN,
    "attack_type",
)

_REQUIRED_EDGE_COLUMNS = {
    "split",
    SOURCE_FILE_COLUMN,
    WINDOW_START_COLUMN,
    "window_start_iso",
    WINDOW_KEY_COLUMN,
    "src_ip",
    "dst_ip",
    "flow_count",
    *EDGE_NUMERIC_FEATURES,
    "edge_label",
    "edge_attack_type",
    "attack_flow_count",
}


def suspicious_devices(edges: pd.DataFrame) -> pd.DataFrame:
    """Return the ``(window_key, ip)`` pairs labelled Suspicious by the rule."""
    sent = edges.groupby([WINDOW_KEY_COLUMN, "src_ip"], as_index=False).agg(
        flows=("flow_count", "sum"), attacks=("attack_flow_count", "sum")
    )
    documented = sent["src_ip"].isin(DOCUMENTED_ATTACKERS) & (sent["attacks"] > 0)
    mostly_attacking = (sent["attacks"] >= LABEL_MIN_ATTACK_FLOWS) & (
        sent["attacks"] >= LABEL_MIN_ATTACK_SHARE * sent["flows"]
    )
    return (
        sent.loc[documented | mostly_attacking, [WINDOW_KEY_COLUMN, "src_ip"]]
        .rename(columns={"src_ip": "ip"})
        .reset_index(drop=True)
    )


def _stable_mode(values: pd.Series) -> str | None:
    cleaned = values.dropna().astype(str)
    if cleaned.empty:
        return None
    counts = cleaned.value_counts()
    top = counts[counts == counts.max()].index.sort_values()
    return str(top[0])


def _empty_node_table() -> pd.DataFrame:
    return pd.DataFrame(columns=list(NODE_TABLE_COLUMNS))


def build_nodes(edges: pd.DataFrame, *, split: str) -> pd.DataFrame:
    """Derive per-window node features and suspicion labels from edges."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    missing = _REQUIRED_EDGE_COLUMNS.difference(edges.columns)
    if missing:
        raise ValueError(f"Missing required edge columns: {sorted(missing)}")
    if edges.empty:
        return _empty_node_table()

    work = edges.copy()
    work["_duration_weight"] = work["duration_mean"] * work["flow_count"]
    base_columns = [
        "split",
        SOURCE_FILE_COLUMN,
        WINDOW_START_COLUMN,
        "window_start_iso",
        WINDOW_KEY_COLUMN,
    ]
    endpoints = pd.concat(
        [
            work[base_columns + ["src_ip"]].rename(columns={"src_ip": "ip"}),
            work[base_columns + ["dst_ip"]].rename(columns={"dst_ip": "ip"}),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=[WINDOW_KEY_COLUMN, "ip"])
    endpoints = endpoints.sort_values(
        [WINDOW_START_COLUMN, SOURCE_FILE_COLUMN, "ip"]
    ).reset_index(drop=True)
    endpoints["node_index"] = endpoints.groupby(
        WINDOW_KEY_COLUMN, sort=False
    ).cumcount()

    outgoing = (
        work.groupby([WINDOW_KEY_COLUMN, "src_ip"], as_index=False)
        .agg(
            out_degree=("dst_ip", "count"),
            out_flow_count=("flow_count", "sum"),
            src_bytes_total=("src_bytes_sum", "sum"),
            src_pkts_total=("src_pkts_sum", "sum"),
            out_duration_weight=("_duration_weight", "sum"),
        )
        .rename(columns={"src_ip": "ip"})
    )
    incoming = (
        work.groupby([WINDOW_KEY_COLUMN, "dst_ip"], as_index=False)
        .agg(
            in_degree=("src_ip", "count"),
            in_flow_count=("flow_count", "sum"),
            dst_bytes_total=("dst_bytes_sum", "sum"),
            dst_pkts_total=("dst_pkts_sum", "sum"),
            in_duration_weight=("_duration_weight", "sum"),
        )
        .rename(columns={"dst_ip": "ip"})
    )
    directions = pd.concat(
        [
            work[[WINDOW_KEY_COLUMN, "src_ip", "dst_ip"]].rename(
                columns={"src_ip": "ip", "dst_ip": "peer"}
            ),
            work[[WINDOW_KEY_COLUMN, "src_ip", "dst_ip"]].rename(
                columns={"dst_ip": "ip", "src_ip": "peer"}
            ),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=[WINDOW_KEY_COLUMN, "ip", "peer"])
    peers = directions.groupby([WINDOW_KEY_COLUMN, "ip"], as_index=False).agg(
        unique_peers=("peer", "nunique")
    )

    attack_edges = work.loc[
        work["edge_label"] == 1, [WINDOW_KEY_COLUMN, "src_ip", "edge_attack_type"]
    ].rename(columns={"src_ip": "ip"})
    attack_nodes = attack_edges.groupby(
        [WINDOW_KEY_COLUMN, "ip"], as_index=False
    )["edge_attack_type"].agg(_stable_mode)
    attack_nodes = attack_nodes.rename(columns={"edge_attack_type": "attack_type"})
    attack_nodes = attack_nodes.merge(
        suspicious_devices(work), on=[WINDOW_KEY_COLUMN, "ip"], how="inner"
    )
    attack_nodes[NODE_LABEL_COLUMN] = 1

    nodes = (
        endpoints.merge(outgoing, on=[WINDOW_KEY_COLUMN, "ip"], how="left")
        .merge(incoming, on=[WINDOW_KEY_COLUMN, "ip"], how="left")
        .merge(peers, on=[WINDOW_KEY_COLUMN, "ip"], how="left")
        .merge(attack_nodes, on=[WINDOW_KEY_COLUMN, "ip"], how="left")
    )
    nodes["in_degree"] = nodes["in_degree"].fillna(0).astype("int64")
    nodes["out_degree"] = nodes["out_degree"].fillna(0).astype("int64")
    nodes["unique_peers"] = nodes["unique_peers"].fillna(0).astype("int64")
    nodes["flow_count"] = (
        nodes["out_flow_count"].fillna(0) + nodes["in_flow_count"].fillna(0)
    ).astype("int64")
    nodes["src_bytes_total"] = nodes["src_bytes_total"].fillna(0.0).astype("float64")
    nodes["dst_bytes_total"] = nodes["dst_bytes_total"].fillna(0.0).astype("float64")
    nodes["src_pkts_total"] = nodes["src_pkts_total"].fillna(0.0).astype("float64")
    nodes["dst_pkts_total"] = nodes["dst_pkts_total"].fillna(0.0).astype("float64")
    safe_flow_count = nodes["flow_count"].where(nodes["flow_count"] > 0, 1)
    nodes["mean_duration"] = (
        (
            nodes["out_duration_weight"].fillna(0.0)
            + nodes["in_duration_weight"].fillna(0.0)
        )
        / safe_flow_count
    ).fillna(0.0)
    nodes["is_internal"] = nodes["ip"].map(
        lambda value: int(is_internal_ip(str(value)))
    )
    nodes[NODE_LABEL_COLUMN] = nodes[NODE_LABEL_COLUMN].fillna(0).astype("int64")
    nodes["attack_type"] = nodes["attack_type"].astype("string")
    nodes["split"] = split
    nodes = nodes.sort_values(
        [WINDOW_START_COLUMN, SOURCE_FILE_COLUMN, "node_index"]
    ).reset_index(drop=True)
    return nodes[list(NODE_TABLE_COLUMNS)]


def _node_checks(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    split: str,
) -> dict[str, bool]:
    endpoint_pairs = set(
        map(
            tuple,
            pd.concat(
                [
                    edges[[WINDOW_KEY_COLUMN, "src_ip"]].rename(
                        columns={"src_ip": "ip"}
                    ),
                    edges[[WINDOW_KEY_COLUMN, "dst_ip"]].rename(
                        columns={"dst_ip": "ip"}
                    ),
                ],
                ignore_index=True,
            )[["window_key", "ip"]].itertuples(index=False, name=None),
        )
    )
    node_pairs = set(
        map(tuple, nodes[[WINDOW_KEY_COLUMN, "ip"]].itertuples(index=False, name=None))
    )
    attack_edges = edges.loc[edges["edge_label"] == 1]
    attack_sources = set(
        map(
            tuple,
            attack_edges[[WINDOW_KEY_COLUMN, "src_ip"]].itertuples(
                index=False, name=None
            ),
        )
    )
    attack_victims = set(
        map(
            tuple,
            attack_edges[[WINDOW_KEY_COLUMN, "dst_ip"]].itertuples(
                index=False, name=None
            ),
        )
    )
    flagged = set(
        map(
            tuple,
            nodes.loc[nodes[NODE_LABEL_COLUMN] == 1, [WINDOW_KEY_COLUMN, "ip"]]
            .itertuples(index=False, name=None),
        )
    )
    expected = set(
        map(tuple, suspicious_devices(edges).itertuples(index=False, name=None))
    )
    contiguous = True
    for _, group in nodes.groupby(WINDOW_KEY_COLUMN, sort=False):
        if list(group["node_index"]) != list(range(len(group))):
            contiguous = False
            break
    suspicious_mask = nodes[NODE_LABEL_COLUMN] == 1
    checks = {
        "edge_endpoints_covered": endpoint_pairs <= node_pairs,
        "node_index_contiguous": contiguous,
        "node_index_unique": not bool(
            nodes.duplicated(subset=[WINDOW_KEY_COLUMN, "node_index"]).any()
        ),
        "suspicious_rule_matches": flagged == expected,
        "suspicious_sent_attacks": flagged <= attack_sources,
        "victims_not_flagged_unless_src": (flagged & attack_victims) <= attack_sources,
        "attack_type_present_for_suspicious": bool(
            nodes.loc[suspicious_mask, "attack_type"].notna().all()
        ),
        "attack_type_absent_for_normal": bool(
            nodes.loc[~suspicious_mask, "attack_type"].isna().all()
        ),
        "no_excluded_ips": not any(
            is_excluded_ip(str(ip)) for ip in nodes["ip"].unique()
        ),
        "no_null_features": bool(
            nodes[list(NODE_FEATURES)].notna().all().all()
        ),
        "no_labels_in_features": set(NODE_FEATURES).isdisjoint(
            FORBIDDEN_FEATURE_COLUMNS
        ),
        "single_split": set(nodes["split"]) <= {split},
    }
    return checks


def build_node_table(
    edge_path: str | Path,
    output_path: str | Path,
    *,
    split: str,
) -> dict[str, Any]:
    """Read an edge table, write its node table, and return a validation report."""
    source = Path(edge_path)
    if not source.is_file():
        raise FileNotFoundError(f"Edge table was not found: {source}")
    edges = pd.read_parquet(source)
    nodes = build_nodes(edges, split=split)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nodes.to_parquet(destination, index=False, compression="zstd")
    checks = _node_checks(nodes, edges, split=split)
    suspicious_mask = nodes[NODE_LABEL_COLUMN] == 1
    attack_windows = (
        int(nodes.groupby(WINDOW_KEY_COLUMN)[NODE_LABEL_COLUMN].max().sum())
        if not nodes.empty
        else 0
    )
    return {
        "split": split,
        "source": str(source),
        "output": str(destination),
        "nodes": int(len(nodes)),
        "windows": int(nodes[WINDOW_KEY_COLUMN].nunique()) if not nodes.empty else 0,
        "internal_nodes": int((nodes["is_internal"] == 1).sum()),
        "suspicious_nodes": int(suspicious_mask.sum()),
        "suspicious_internal_nodes": int(
            (suspicious_mask & (nodes["is_internal"] == 1)).sum()
        ),
        "attack_windows": attack_windows,
        "label_rule": {
            "documented_attackers": sorted(DOCUMENTED_ATTACKERS),
            "min_attack_flows": LABEL_MIN_ATTACK_FLOWS,
            "min_attack_share": LABEL_MIN_ATTACK_SHARE,
        },
        "suspicious_by_ip": {
            str(ip): int(count)
            for ip, count in nodes.loc[suspicious_mask, "ip"].value_counts().items()
        },
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build per-window node tables from aggregated edge tables."
    )
    parser.add_argument(
        "--edges-dir",
        type=Path,
        default=project_root / "data/graphs/edge_tables",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data/graphs/node_tables",
    )
    args = parser.parse_args()

    reports: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        reports[split] = build_node_table(
            args.edges_dir / f"{split}.parquet",
            args.output_dir / f"{split}.parquet",
            split=split,
        )
    payload = {
        "splits": reports,
        "all_checks_passed": all(
            report["all_checks_passed"] for report in reports.values()
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "node_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "all_checks_passed": payload["all_checks_passed"],
                "splits": {
                    split: {
                        "nodes": report["nodes"],
                        "windows": report["windows"],
                        "internal_nodes": report["internal_nodes"],
                        "suspicious_nodes": report["suspicious_nodes"],
                        "attack_windows": report["attack_windows"],
                    }
                    for split, report in reports.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
