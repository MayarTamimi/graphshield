"""Build the full GraphShield graph pipeline and its manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .edges import build_edge_table
from .features import (
    ENCODER_FILENAME,
    ENCODER_VERSION,
    encode_split,
    encoder_checks,
    fit_encoder,
    load_encoder,
    save_encoder,
)
from .nodes import build_node_table
from .pyg_export import (
    PYG_EDGE_FEATURE_NAMES,
    export_split_graphs,
)
from .schema import (
    DEFAULT_WINDOW,
    EDGE_CATEGORICAL_FEATURES,
    FORBIDDEN_FEATURE_COLUMNS,
    NODE_FEATURES,
    SPLITS,
)


def build_pipeline(
    splits_dir: str | Path,
    output_dir: str | Path,
    *,
    window: str = DEFAULT_WINDOW,
) -> dict[str, Any]:
    """Run edge -> node -> encoder -> PyG export and write reports/manifest."""
    splits_path = Path(splits_dir)
    output_path = Path(output_dir)
    for split in SPLITS:
        source = splits_path / f"{split}.parquet"
        if not source.is_file():
            raise FileNotFoundError(f"Split parquet was not found: {source}")

    edge_dir = output_path / "edge_tables"
    node_dir = output_path / "node_tables"
    pyg_dir = output_path / "pyg"

    edge_reports: dict[str, dict[str, Any]] = {}
    node_reports: dict[str, dict[str, Any]] = {}
    edges_by_split: dict[str, pd.DataFrame] = {}
    nodes_by_split: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        edge_report = build_edge_table(
            splits_path / f"{split}.parquet",
            edge_dir / f"{split}.parquet",
            split=split,
            window=window,
        )
        node_report = build_node_table(
            edge_dir / f"{split}.parquet",
            node_dir / f"{split}.parquet",
            split=split,
        )
        edge_reports[split] = edge_report
        node_reports[split] = node_report
        edges_by_split[split] = pd.read_parquet(edge_dir / f"{split}.parquet")
        nodes_by_split[split] = pd.read_parquet(node_dir / f"{split}.parquet")
    _write_json(
        edge_dir / "edge_report.json",
        {
            "window": window,
            "splits": edge_reports,
            "all_checks_passed": all(
                report["all_checks_passed"] for report in edge_reports.values()
            ),
        },
    )
    _write_json(
        node_dir / "node_report.json",
        {
            "splits": node_reports,
            "all_checks_passed": all(
                report["all_checks_passed"] for report in node_reports.values()
            ),
        },
    )

    encoder = fit_encoder(edges_by_split["train"], nodes_by_split["train"])
    enc_checks = encoder_checks(encoder)
    encoder_path = save_encoder(encoder, output_path / ENCODER_FILENAME)
    reloaded = load_encoder(encoder_path)
    feature_splits: dict[str, dict[str, Any]] = {}
    encoded_edges: dict[str, pd.DataFrame] = {}
    encoded_nodes: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        edges_encoded, nodes_encoded, split_checks = encode_split(
            edges_by_split[split], nodes_by_split[split], reloaded
        )
        encoded_edges[split] = edges_encoded
        encoded_nodes[split] = nodes_encoded
        feature_splits[split] = {
            "encoded_edges": int(len(edges_encoded)),
            "encoded_nodes": int(len(nodes_encoded)),
            "checks": split_checks,
            "all_checks_passed": all(split_checks.values()),
        }
    _write_json(
        output_path / "feature_report.json",
        {
            "fit_split": "train",
            "encoder_path": str(encoder_path),
            "categorical_vocab_sizes": {
                column: len(spec["vocab"])
                for column, spec in reloaded["categorical"].items()
            },
            "edge_feature_count": len(PYG_EDGE_FEATURE_NAMES) - 1,
            "node_feature_count": len(NODE_FEATURES),
            "encoder_checks": enc_checks,
            "splits": feature_splits,
            "all_checks_passed": all(enc_checks.values())
            and all(report["all_checks_passed"] for report in feature_splits.values()),
        },
    )

    pyg_splits: dict[str, dict[str, Any]] = {}
    manifest_graphs: list[dict[str, Any]] = []
    for split in SPLITS:
        split_report = export_split_graphs(
            split=split,
            nodes=nodes_by_split[split],
            edges=edges_by_split[split],
            node_features=encoded_nodes[split],
            edge_features=encoded_edges[split],
            output_dir=pyg_dir / split,
        )
        split_report["all_checks_passed"] = split_report["all_checks_passed"] and all(
            feature_splits[split]["checks"].values()
        )
        pyg_splits[split] = split_report
        for entry in split_report["graph_entries"]:
            manifest_entry = dict(entry)
            manifest_entry["relative_path"] = (
                Path("pyg") / split / entry["filename"]
            ).as_posix()
            manifest_graphs.append(manifest_entry)

    manifest_checks = _manifest_checks(
        edge_reports=edge_reports,
        node_reports=node_reports,
        enc_checks=enc_checks,
        feature_splits=feature_splits,
        pyg_splits=pyg_splits,
        manifest_graphs=manifest_graphs,
        output_path=output_path,
    )
    manifest = {
        "window": window,
        "encoder_version": ENCODER_VERSION,
        "node_feature_names": list(NODE_FEATURES),
        "edge_feature_names": list(PYG_EDGE_FEATURE_NAMES),
        "categorical_edge_features": {
            column: {
                "column_index": PYG_EDGE_FEATURE_NAMES.index(column),
                "vocab_size": len(reloaded["categorical"][column]["vocab"]),
            }
            for column in EDGE_CATEGORICAL_FEATURES
        },
        "targets": {
            "node": (
                "y: 1 = Suspicious (documented attacker that sent an attack flow, "
                "or >= 10 attack flows forming >= 50% of its outgoing flows)"
            ),
            "edge": "edge_label: 1 iff any aggregated flow has label 1 (auxiliary)",
        },
        "graph_format": (
            "torch_geometric.data.Data saved with torch.save; "
            "load with torch.load(path, weights_only=False)"
        ),
        "splits": {
            split: {
                "graphs": report["graphs"],
                "nodes": report["nodes"],
                "directed_edges": report["directed_edges"],
                "edges_with_reverse": report["edges_with_reverse"],
                "suspicious_nodes": report["suspicious_nodes"],
                "graphs_with_suspicious": report["graphs_with_suspicious"],
                "output_dir": (Path("pyg") / split).as_posix(),
            }
            for split, report in pyg_splits.items()
        },
        "graphs": manifest_graphs,
        "checks": manifest_checks,
        "all_checks_passed": all(manifest_checks.values()),
    }
    manifest_path = output_path / "graph_manifest.json"
    _write_json(manifest_path, manifest)

    pipeline_report = {
        "window": window,
        "splits_dir": str(splits_path),
        "output_dir": str(output_path),
        "manifest_path": str(manifest_path),
        "encoder_path": str(encoder_path),
        "edge_reports": edge_reports,
        "node_reports": node_reports,
        "encoder_checks": enc_checks,
        "feature_splits": feature_splits,
        "pyg_splits": {
            split: {
                key: value
                for key, value in report.items()
                if key != "graph_entries"
            }
            for split, report in pyg_splits.items()
        },
        "manifest_checks": manifest_checks,
        "all_checks_passed": manifest["all_checks_passed"],
    }
    _write_json(output_path / "pipeline_report.json", pipeline_report)
    return {
        "all_checks_passed": bool(pipeline_report["all_checks_passed"]),
        "manifest_path": str(manifest_path),
        "pipeline_report_path": str(output_path / "pipeline_report.json"),
        "splits": {
            split: {
                "graphs": manifest["splits"][split]["graphs"],
                "nodes": manifest["splits"][split]["nodes"],
                "directed_edges": manifest["splits"][split]["directed_edges"],
                "graphs_with_suspicious": manifest["splits"][split][
                    "graphs_with_suspicious"
                ],
            }
            for split in SPLITS
        },
    }


def _manifest_checks(
    *,
    edge_reports: dict[str, dict[str, Any]],
    node_reports: dict[str, dict[str, Any]],
    enc_checks: dict[str, bool],
    feature_splits: dict[str, dict[str, Any]],
    pyg_splits: dict[str, dict[str, Any]],
    manifest_graphs: list[dict[str, Any]],
    output_path: Path,
) -> dict[str, bool]:
    relative_paths = [entry["relative_path"] for entry in manifest_graphs]
    feature_names = set(NODE_FEATURES) | set(PYG_EDGE_FEATURE_NAMES)
    return {
        "edge_checks_passed": all(
            report["all_checks_passed"] for report in edge_reports.values()
        ),
        "node_checks_passed": all(
            report["all_checks_passed"] for report in node_reports.values()
        ),
        "encoder_checks_passed": all(enc_checks.values()),
        "feature_checks_passed": all(
            report["all_checks_passed"] for report in feature_splits.values()
        ),
        "pyg_checks_passed": all(
            report["all_checks_passed"] for report in pyg_splits.values()
        ),
        "split_window_counts_agree": all(
            edge_reports[split]["windows"]
            == node_reports[split]["windows"]
            == pyg_splits[split]["graphs"]
            for split in SPLITS
        ),
        "node_totals_agree": all(
            node_reports[split]["nodes"] == pyg_splits[split]["nodes"]
            for split in SPLITS
        ),
        "edge_totals_agree": all(
            edge_reports[split]["kept_edges"]
            == pyg_splits[split]["directed_edges"]
            for split in SPLITS
        ),
        "relative_paths_unique": len(relative_paths) == len(set(relative_paths)),
        "relative_paths_exist": all(
            (output_path / relative).is_file() for relative in relative_paths
        ),
        "no_forbidden_features": feature_names.isdisjoint(FORBIDDEN_FEATURE_COLUMNS),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build the full GraphShield graph pipeline and manifest."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=project_root / "data/splits",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data/graphs",
    )
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    args = parser.parse_args()
    summary = build_pipeline(
        args.splits_dir, args.output_dir, window=args.window
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
