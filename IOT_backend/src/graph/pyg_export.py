"""Export per-window graph tables to torch_geometric Data files."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .features import (
    ENCODER_FILENAME,
    encode_split,
    encoder_checks,
    load_encoder,
)
from .schema import (
    EDGE_FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    NODE_FEATURES,
    NODE_LABEL_COLUMN,
    SOURCE_FILE_COLUMN,
    SPLITS,
    WINDOW_KEY_COLUMN,
    WINDOW_START_COLUMN,
)

PYG_EDGE_FEATURE_NAMES = (*EDGE_FEATURE_COLUMNS, "is_reverse")

_REQUIRED_NODE_COLUMNS = {
    "split",
    SOURCE_FILE_COLUMN,
    WINDOW_START_COLUMN,
    "window_start_iso",
    WINDOW_KEY_COLUMN,
    "node_index",
    "ip",
    "is_internal",
    NODE_LABEL_COLUMN,
    "attack_type",
}

_REQUIRED_EDGE_COLUMNS = {
    "split",
    WINDOW_KEY_COLUMN,
    "src_ip",
    "dst_ip",
    "edge_label",
}


def safe_graph_filename(window_key: str) -> str:
    """Return a collision-free Windows-safe filename for a window key."""
    parts = window_key.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Unexpected window key format: {window_key!r}")
    _, source_file, window_start_iso = parts
    if not source_file or any(char in source_file for char in '/\\:*?"<>|'):
        raise ValueError(f"Unsafe source file name in window key: {window_key!r}")
    stem = Path(source_file).stem
    if not stem or stem in {".", ".."}:
        raise ValueError(f"Unsafe source file name in window key: {window_key!r}")
    iso_safe = window_start_iso.replace(":", "-")
    if any(char in iso_safe for char in '/\\:*?"<>|'):
        raise ValueError(f"Unsafe window start in window key: {window_key!r}")
    return f"{stem}__{iso_safe}.pt"


def build_window_graph(
    *,
    window_key: str,
    split: str,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    node_features: pd.DataFrame,
    edge_features: pd.DataFrame,
) -> Data:
    """Build one PyG Data object for a single window including reverse edges."""
    missing_nodes = _REQUIRED_NODE_COLUMNS.difference(nodes.columns)
    if missing_nodes:
        raise ValueError(f"Missing required node columns: {sorted(missing_nodes)}")
    missing_edges = _REQUIRED_EDGE_COLUMNS.difference(edges.columns)
    if missing_edges:
        raise ValueError(f"Missing required edge columns: {sorted(missing_edges)}")
    if list(node_features.columns) != list(NODE_FEATURES):
        raise ValueError("node_features columns do not match the node feature schema")
    if list(edge_features.columns) != list(EDGE_FEATURE_COLUMNS):
        raise ValueError("edge_features columns do not match the edge feature schema")
    if not node_features.index.equals(nodes.index):
        raise ValueError("node_features index is not aligned with the node table slice")
    if not edge_features.index.equals(edges.index):
        raise ValueError("edge_features index is not aligned with the edge table slice")
    if nodes.empty or edges.empty:
        raise ValueError(f"Window {window_key!r} has no nodes or edges")
    if set(nodes[WINDOW_KEY_COLUMN]) != {window_key} or set(
        edges[WINDOW_KEY_COLUMN]
    ) != {window_key}:
        raise ValueError(f"Rows do not all belong to window {window_key!r}")
    if set(nodes["split"]) != {split} or set(edges["split"]) != {split}:
        raise ValueError(f"Rows do not all belong to split {split!r}")
    if list(nodes["node_index"]) != list(range(len(nodes))):
        raise ValueError(f"Node indexes are not contiguous in window {window_key!r}")

    node_count = int(len(nodes))
    edge_count = int(len(edges))
    ip_to_index = dict(zip(nodes["ip"].astype(str), nodes["node_index"].astype(int)))
    unknown_sources = set(edges["src_ip"].astype(str)) - set(ip_to_index)
    unknown_targets = set(edges["dst_ip"].astype(str)) - set(ip_to_index)
    if unknown_sources or unknown_targets:
        raise ValueError(
            f"Edges reference unknown nodes in window {window_key!r}: "
            f"sources={sorted(unknown_sources)}, targets={sorted(unknown_targets)}"
        )

    x = torch.as_tensor(
        node_features.to_numpy(dtype=np.float32, copy=True), dtype=torch.float32
    )
    forward_features = torch.as_tensor(
        edge_features.to_numpy(dtype=np.float32, copy=True), dtype=torch.float32
    )
    forward_src = torch.as_tensor(
        edges["src_ip"].map(ip_to_index).to_numpy(dtype=np.int64, copy=True),
        dtype=torch.long,
    )
    forward_dst = torch.as_tensor(
        edges["dst_ip"].map(ip_to_index).to_numpy(dtype=np.int64, copy=True),
        dtype=torch.long,
    )
    forward_index = torch.stack([forward_src, forward_dst], dim=0)
    reverse_index = forward_index.flip(0)
    edge_index = torch.cat([forward_index, reverse_index], dim=1)
    reverse_features = torch.cat(
        [
            forward_features,
            forward_features,
        ],
        dim=0,
    )
    is_reverse = torch.cat(
        [
            torch.zeros(edge_count, 1, dtype=torch.float32),
            torch.ones(edge_count, 1, dtype=torch.float32),
        ],
        dim=0,
    )
    edge_attr = torch.cat([reverse_features, is_reverse], dim=1)
    forward_labels = torch.as_tensor(
        edges["edge_label"].to_numpy(dtype=np.int64, copy=True), dtype=torch.long
    )
    edge_label = torch.cat([forward_labels, forward_labels], dim=0)
    y = torch.as_tensor(
        nodes[NODE_LABEL_COLUMN].to_numpy(dtype=np.float32, copy=True),
        dtype=torch.float32,
    )
    internal_mask = torch.as_tensor(
        nodes["is_internal"].to_numpy(dtype=bool, copy=True), dtype=torch.bool
    )
    attack_types = (
        nodes["attack_type"].fillna("").astype(str).tolist()
    )
    source_file = str(nodes[SOURCE_FILE_COLUMN].iloc[0])
    window_start_iso = str(nodes["window_start_iso"].iloc[0])

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        edge_label=edge_label,
        internal_mask=internal_mask,
        global_ip=nodes["ip"].astype(str).tolist(),
        attack_type=attack_types,
        window_key=window_key,
        split=split,
        source_file=source_file,
        window_start_iso=window_start_iso,
        num_nodes=node_count,
    )


def graph_checks(
    data: Data,
    *,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    window_key: str,
) -> dict[str, bool]:
    """Validate tensor shapes, edge alignment, reverse edges, and feature safety."""
    node_count = int(len(nodes))
    edge_count = int(len(edges))
    ip_to_index = dict(zip(nodes["ip"].astype(str), nodes["node_index"].astype(int)))
    expected_forward = torch.as_tensor(
        np.stack(
            [
                edges["src_ip"].map(ip_to_index).to_numpy(dtype=np.int64, copy=True),
                edges["dst_ip"].map(ip_to_index).to_numpy(dtype=np.int64, copy=True),
            ]
        ),
        dtype=torch.long,
    )
    expected_labels = torch.as_tensor(
        edges["edge_label"].to_numpy(dtype=np.int64, copy=True), dtype=torch.long
    )
    expected_y = torch.as_tensor(
        nodes[NODE_LABEL_COLUMN].to_numpy(dtype=np.float32, copy=True),
        dtype=torch.float32,
    )
    feature_names = set(PYG_EDGE_FEATURE_NAMES) | set(NODE_FEATURES)
    forward_index = data.edge_index[:, :edge_count]
    reverse_index = data.edge_index[:, edge_count:]
    forward_attr = data.edge_attr[:edge_count]
    reverse_attr = data.edge_attr[edge_count:]
    checks = {
        "x_shape": tuple(data.x.shape) == (node_count, len(NODE_FEATURES)),
        "edge_index_shape": tuple(data.edge_index.shape) == (2, 2 * edge_count),
        "edge_attr_shape": tuple(data.edge_attr.shape)
        == (2 * edge_count, len(PYG_EDGE_FEATURE_NAMES)),
        "y_shape": tuple(data.y.shape) == (node_count,),
        "edge_label_shape": tuple(data.edge_label.shape) == (2 * edge_count,),
        "internal_mask_shape": tuple(data.internal_mask.shape) == (node_count,),
        "y_matches_nodes": bool(torch.equal(data.y, expected_y)),
        "internal_mask_matches": bool(
            torch.equal(
                data.internal_mask,
                torch.as_tensor(
                    nodes["is_internal"].to_numpy(dtype=bool, copy=True),
                    dtype=torch.bool,
                ),
            )
        ),
        "global_ip_order": data.global_ip == nodes["ip"].astype(str).tolist(),
        "attack_type_length": len(data.attack_type) == node_count,
        "forward_edges_match": bool(torch.equal(forward_index, expected_forward)),
        "reverse_edges_flipped": bool(
            torch.equal(
                reverse_index,
                expected_forward.flip(0),
            )
        ),
        "no_self_loops": bool((forward_index[0] != forward_index[1]).all()),
        "edge_endpoints_in_range": bool(
            edge_count == 0
            or (
                int(data.edge_index.min()) >= 0
                and int(data.edge_index.max()) < node_count
            )
        ),
        "is_reverse_flags": bool(
            (forward_attr[:, -1] == 0).all() and (reverse_attr[:, -1] == 1).all()
        ),
        "reverse_features_match": bool(
            torch.equal(forward_attr[:, :-1], reverse_attr[:, :-1])
        ),
        "forward_edge_labels_match": bool(
            torch.equal(data.edge_label[:edge_count], expected_labels)
        ),
        "reverse_edge_labels_match": bool(
            torch.equal(data.edge_label[edge_count:], expected_labels)
        ),
        "features_finite": bool(
            torch.isfinite(data.x).all() and torch.isfinite(data.edge_attr).all()
        ),
        "no_forbidden_features": feature_names.isdisjoint(FORBIDDEN_FEATURE_COLUMNS),
        "window_key_matches": data.window_key == window_key,
        "single_split": set(nodes["split"]) == set(edges["split"]) == {data.split},
        "single_source_file": len(set(nodes[SOURCE_FILE_COLUMN])) == 1
        and data.source_file == str(nodes[SOURCE_FILE_COLUMN].iloc[0]),
        "single_window_start": data.window_start_iso
        == str(nodes["window_start_iso"].iloc[0]),
    }
    return checks


def export_split_graphs(
    *,
    split: str,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    node_features: pd.DataFrame,
    edge_features: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Write all PyG graphs for one split, clearing stale files first."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    missing_nodes = _REQUIRED_NODE_COLUMNS.difference(nodes.columns)
    if missing_nodes:
        raise ValueError(f"Missing required node columns: {sorted(missing_nodes)}")
    missing_edges = _REQUIRED_EDGE_COLUMNS.difference(edges.columns)
    if missing_edges:
        raise ValueError(f"Missing required edge columns: {sorted(missing_edges)}")
    if set(nodes["split"]) != {split} or set(edges["split"]) != {split}:
        raise ValueError(f"Input tables must belong to split {split!r}")
    if nodes.empty or edges.empty:
        raise ValueError(f"Split {split!r} has no nodes or edges to export")

    destination = Path(output_dir)
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    node_groups = {
        key: index
        for key, index in nodes.groupby(WINDOW_KEY_COLUMN, sort=False).groups.items()
    }
    edge_groups = {
        key: index
        for key, index in edges.groupby(WINDOW_KEY_COLUMN, sort=False).groups.items()
    }
    node_keys = set(node_groups)
    edge_keys = set(edge_groups)

    entries: list[dict[str, Any]] = []
    all_graph_checks_passed = True
    for window_key, node_index in node_groups.items():
        ordered_node_labels = (
            nodes.loc[node_index].sort_values("node_index").index
        )
        nodes_window = nodes.loc[ordered_node_labels].reset_index(drop=True)
        node_features_window = node_features.loc[ordered_node_labels].reset_index(
            drop=True
        )
        edge_index = edge_groups[window_key]
        edges_window = edges.loc[edge_index].reset_index(drop=True)
        edge_features_window = edge_features.loc[edge_index].reset_index(drop=True)

        data = build_window_graph(
            window_key=str(window_key),
            split=split,
            nodes=nodes_window,
            edges=edges_window,
            node_features=node_features_window,
            edge_features=edge_features_window,
        )
        checks = graph_checks(
            data,
            nodes=nodes_window,
            edges=edges_window,
            window_key=str(window_key),
        )
        filename = safe_graph_filename(str(window_key))
        path = destination / filename
        torch.save(data, path)
        checks_passed = all(checks.values())
        all_graph_checks_passed = all_graph_checks_passed and checks_passed
        entries.append(
            {
                "split": split,
                "window_key": str(window_key),
                "source_file": data.source_file,
                "window_start_iso": data.window_start_iso,
                "filename": filename,
                "num_nodes": int(data.num_nodes),
                "num_directed_edges": int(len(edges_window)),
                "num_edges": int(data.edge_index.shape[1]),
                "suspicious_nodes": int(data.y.sum().item()),
                "has_suspicious": bool(data.y.sum().item() > 0),
                "checks_passed": checks_passed,
                "failed_checks": sorted(
                    name for name, passed in checks.items() if not passed
                ),
            }
        )

    filenames = [entry["filename"] for entry in entries]
    checks = {
        "node_and_edge_windows_match": node_keys == edge_keys,
        "all_windows_exported": len(entries) == len(node_keys),
        "filenames_unique": len(filenames) == len(set(filenames)),
        "filenames_safe": all(
            ":" not in name and "/" not in name and "\\" not in name
            for name in filenames
        )
        and all(not name.lower().endswith(".csv") for name in filenames),
        "node_conservation": sum(entry["num_nodes"] for entry in entries)
        == int(len(nodes)),
        "edge_conservation": sum(
            entry["num_directed_edges"] for entry in entries
        )
        == int(len(edges)),
        "all_graph_checks_passed": all_graph_checks_passed,
        "empty_windows_absent": all(
            entry["num_nodes"] > 0 and entry["num_directed_edges"] > 0
            for entry in entries
        ),
    }
    return {
        "split": split,
        "output_dir": str(destination),
        "graphs": len(entries),
        "nodes": int(sum(entry["num_nodes"] for entry in entries)),
        "directed_edges": int(
            sum(entry["num_directed_edges"] for entry in entries)
        ),
        "edges_with_reverse": int(sum(entry["num_edges"] for entry in entries)),
        "suspicious_nodes": int(
            sum(entry["suspicious_nodes"] for entry in entries)
        ),
        "graphs_with_suspicious": int(
            sum(1 for entry in entries if entry["has_suspicious"])
        ),
        "graph_entries": entries,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Export encoded window tables to PyG Data files."
    )
    parser.add_argument(
        "--graphs-dir",
        type=Path,
        default=project_root / "data/graphs",
    )
    args = parser.parse_args()

    graphs_dir: Path = args.graphs_dir
    edge_dir = graphs_dir / "edge_tables"
    node_dir = graphs_dir / "node_tables"
    encoder = load_encoder(graphs_dir / ENCODER_FILENAME)
    encoder_checks_result = encoder_checks(encoder)

    reports: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        edges = pd.read_parquet(edge_dir / f"{split}.parquet")
        nodes = pd.read_parquet(node_dir / f"{split}.parquet")
        encoded_edges, encoded_nodes, feature_checks = encode_split(
            edges, nodes, encoder
        )
        report = export_split_graphs(
            split=split,
            nodes=nodes,
            edges=edges,
            node_features=encoded_nodes,
            edge_features=encoded_edges,
            output_dir=graphs_dir / "pyg" / split,
        )
        report["feature_checks"] = feature_checks
        report["all_checks_passed"] = report["all_checks_passed"] and all(
            feature_checks.values()
        )
        reports[split] = report

    payload = {
        "node_feature_names": list(NODE_FEATURES),
        "edge_feature_names": list(PYG_EDGE_FEATURE_NAMES),
        "encoder_checks": encoder_checks_result,
        "splits": {
            split: {
                key: value
                for key, value in report.items()
                if key != "graph_entries"
            }
            for split, report in reports.items()
        },
        "graphs": [
            entry for report in reports.values() for entry in report["graph_entries"]
        ],
        "all_checks_passed": all(encoder_checks_result.values())
        and all(report["all_checks_passed"] for report in reports.values()),
    }
    report_path = graphs_dir / "pyg_report.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "all_checks_passed": payload["all_checks_passed"],
                "report_path": str(report_path),
                "splits": {
                    split: {
                        "graphs": report["graphs"],
                        "nodes": report["nodes"],
                        "directed_edges": report["directed_edges"],
                        "graphs_with_suspicious": report["graphs_with_suspicious"],
                    }
                    for split, report in reports.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
