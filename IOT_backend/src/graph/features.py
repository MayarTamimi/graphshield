"""Fit train-only feature encoders and encode graph edge/node tables."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema import (
    CATEGORICAL_UNKNOWN_TOKEN,
    EDGE_CATEGORICAL_FEATURES,
    EDGE_FEATURE_COLUMNS,
    EDGE_NUMERIC_FEATURES,
    FORBIDDEN_FEATURE_COLUMNS,
    NODE_FEATURES,
    NODE_NUMERIC_FEATURES,
    SERVICE_MISSING_TOKEN,
    SPLITS,
)

ENCODER_VERSION = 2
ENCODER_FILENAME = "encoders.json"
_STD_FLOOR = 1e-12


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required {name} columns: {sorted(missing)}")


def _signed_log1p(values: pd.Series) -> pd.Series:
    """Compress heavy-tailed counts and bytes before standardization."""
    values = values.astype("float64")
    return np.sign(values) * np.log1p(values.abs())


def _numeric_stats(
    frame: pd.DataFrame, columns: tuple[str, ...]
) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for column in columns:
        values = _signed_log1p(frame[column])
        if not np.isfinite(values.to_numpy(dtype="float64")).all():
            raise ValueError(f"Non-finite values found in numeric feature {column!r}")
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        if not math.isfinite(std) or std < _STD_FLOOR:
            # Use the exact constant so rounding in the mean cannot leave residue.
            mean, std = float(values.iloc[0]), 1.0
        stats[column] = {"mean": mean, "std": std}
    return stats


def _missing_token(column: str) -> str:
    if column == "service":
        return SERVICE_MISSING_TOKEN
    return CATEGORICAL_UNKNOWN_TOKEN


def _categorical_vocab(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    values = frame[column].astype("string").fillna(_missing_token(column))
    observed = sorted(set(values.astype(str)) - {CATEGORICAL_UNKNOWN_TOKEN})
    vocab = [CATEGORICAL_UNKNOWN_TOKEN, *observed]
    return {
        "vocab": vocab,
        "index": {token: position for position, token in enumerate(vocab)},
    }


def fit_encoder(
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    *,
    fit_split: str = "train",
) -> dict[str, Any]:
    """Fit categorical vocabularies and numeric standardization on training data only."""
    if fit_split != "train":
        raise ValueError(f"Encoder must be fit on train only, got {fit_split!r}")
    if edges.empty or nodes.empty:
        raise ValueError("Cannot fit encoder on empty edge or node tables")
    _require_columns(edges, (EDGE_CATEGORICAL_FEATURES + EDGE_NUMERIC_FEATURES), "edge")
    _require_columns(nodes, NODE_NUMERIC_FEATURES, "node")
    for name, frame in (("edge", edges), ("node", nodes)):
        if "split" in frame.columns and set(frame["split"]) != {"train"}:
            raise ValueError(f"Refusing to fit encoder on non-train {name} table")

    encoder: dict[str, Any] = {
        "version": ENCODER_VERSION,
        "fit_split": fit_split,
        "numeric_transform": "signed_log1p",
        "edge_numeric": _numeric_stats(edges, EDGE_NUMERIC_FEATURES),
        "node_numeric": _numeric_stats(nodes, NODE_NUMERIC_FEATURES),
        "categorical": {
            column: _categorical_vocab(edges, column)
            for column in EDGE_CATEGORICAL_FEATURES
        },
        "edge_feature_columns": list(EDGE_FEATURE_COLUMNS),
        "node_feature_columns": list(NODE_FEATURES),
        "fitted_edges": int(len(edges)),
        "fitted_nodes": int(len(nodes)),
    }
    return encoder


def encoder_checks(encoder: dict[str, Any]) -> dict[str, bool]:
    """Validate that an encoder has complete, finite, leak-free feature specs."""
    categorical = encoder.get("categorical", {})
    checks = {
        "version_supported": encoder.get("version") == ENCODER_VERSION,
        "numeric_transform_supported": encoder.get("numeric_transform")
        == "signed_log1p",
        "fit_split_is_train": encoder.get("fit_split") == "train",
        "edge_feature_columns_match": encoder.get("edge_feature_columns")
        == list(EDGE_FEATURE_COLUMNS),
        "node_feature_columns_match": encoder.get("node_feature_columns")
        == list(NODE_FEATURES),
        "edge_numeric_complete": set(encoder.get("edge_numeric", {}))
        == set(EDGE_NUMERIC_FEATURES),
        "node_numeric_complete": set(encoder.get("node_numeric", {}))
        == set(NODE_NUMERIC_FEATURES),
        "categorical_complete": set(categorical) == set(EDGE_CATEGORICAL_FEATURES),
        "unknown_token_index_zero": all(
            spec.get("index", {}).get(CATEGORICAL_UNKNOWN_TOKEN) == 0
            for spec in categorical.values()
        ),
        "std_positive": all(
            spec.get("std", 0.0) > 0 and math.isfinite(spec.get("std", 0.0))
            for section in ("edge_numeric", "node_numeric")
            for spec in encoder.get(section, {}).values()
        ),
        "no_labels_in_features": (
            set(EDGE_FEATURE_COLUMNS) | set(NODE_FEATURES)
        ).isdisjoint(FORBIDDEN_FEATURE_COLUMNS),
    }
    return checks


def encode_edges(edges: pd.DataFrame, encoder: dict[str, Any]) -> pd.DataFrame:
    """Standardize numeric edge features and index categorical tokens."""
    _require_columns(edges, EDGE_FEATURE_COLUMNS, "edge")
    encoded: dict[str, Any] = {}
    for column in EDGE_NUMERIC_FEATURES:
        spec = encoder["edge_numeric"][column]
        values = (
            (_signed_log1p(edges[column]) - spec["mean"]) / spec["std"]
        ).to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError(f"Edge feature {column!r} produced non-finite values")
        encoded[column] = values
    for column in EDGE_CATEGORICAL_FEATURES:
        spec = encoder["categorical"][column]
        tokens = (
            edges[column].astype("string").fillna(_missing_token(column)).astype(str)
        )
        encoded[column] = (
            tokens.map(spec["index"])
            .fillna(spec["index"][CATEGORICAL_UNKNOWN_TOKEN])
            .astype("int64")
            .to_numpy()
        )
    return pd.DataFrame(encoded, index=edges.index, columns=list(EDGE_FEATURE_COLUMNS))


def encode_nodes(nodes: pd.DataFrame, encoder: dict[str, Any]) -> pd.DataFrame:
    """Standardize numeric node features and pass through binary indicators."""
    _require_columns(nodes, NODE_FEATURES, "node")
    encoded: dict[str, Any] = {}
    for column in NODE_NUMERIC_FEATURES:
        spec = encoder["node_numeric"][column]
        values = (
            (_signed_log1p(nodes[column]) - spec["mean"]) / spec["std"]
        ).to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError(f"Node feature {column!r} produced non-finite values")
        encoded[column] = values
    encoded["is_internal"] = nodes["is_internal"].astype("float64").to_numpy()
    return pd.DataFrame(encoded, index=nodes.index, columns=list(NODE_FEATURES))


def save_encoder(encoder: dict[str, Any], path: str | Path) -> Path:
    """Write the fitted encoder specification as JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(encoder, indent=2), encoding="utf-8")
    return destination


def load_encoder(path: str | Path) -> dict[str, Any]:
    """Read a fitted encoder specification from JSON."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Encoder file was not found: {source}")
    encoder: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    checks = encoder_checks(encoder)
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"Encoder failed validation: {failed}")
    return encoder


def _encoding_checks(
    encoded_edges: pd.DataFrame,
    encoded_nodes: pd.DataFrame,
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    encoder: dict[str, Any],
) -> dict[str, bool]:
    numeric_edge_columns = list(EDGE_NUMERIC_FEATURES)
    return {
        "edge_columns_match": list(encoded_edges.columns) == list(EDGE_FEATURE_COLUMNS),
        "node_columns_match": list(encoded_nodes.columns) == list(NODE_FEATURES),
        "row_counts_preserved": (
            len(encoded_edges) == len(edges) and len(encoded_nodes) == len(nodes)
        ),
        "edge_numeric_finite": bool(
            np.isfinite(
                encoded_edges[numeric_edge_columns].to_numpy(dtype="float64")
            ).all()
        ),
        "node_numeric_finite": bool(
            np.isfinite(
                encoded_nodes[list(NODE_NUMERIC_FEATURES)].to_numpy(dtype="float64")
            ).all()
        ),
        "categorical_in_vocab_range": all(
            bool(
                encoded_edges[column]
                .between(0, len(encoder["categorical"][column]["vocab"]) - 1)
                .all()
            )
            for column in EDGE_CATEGORICAL_FEATURES
        ),
        "indexes_preserved": encoded_edges.index.equals(edges.index)
        and encoded_nodes.index.equals(nodes.index),
    }


def encode_split(
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    encoder: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, bool]]:
    """Encode one split's edge and node tables and validate shape/integrity."""
    encoded_edges = encode_edges(edges, encoder)
    encoded_nodes = encode_nodes(nodes, encoder)
    checks = _encoding_checks(encoded_edges, encoded_nodes, edges, nodes, encoder)
    return encoded_edges, encoded_nodes, checks


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Fit train-only encoders and encode edge/node tables."
    )
    parser.add_argument(
        "--edge-tables-dir",
        type=Path,
        default=project_root / "data/graphs/edge_tables",
    )
    parser.add_argument(
        "--node-tables-dir",
        type=Path,
        default=project_root / "data/graphs/node_tables",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "data/graphs" / ENCODER_FILENAME,
    )
    args = parser.parse_args()

    edges = {
        split: pd.read_parquet(args.edge_tables_dir / f"{split}.parquet")
        for split in SPLITS
    }
    nodes = {
        split: pd.read_parquet(args.node_tables_dir / f"{split}.parquet")
        for split in SPLITS
    }
    encoder = fit_encoder(edges["train"], nodes["train"])
    checks = encoder_checks(encoder)
    output = save_encoder(encoder, args.output)
    reloaded = load_encoder(output)

    reports: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        encoded_edges, encoded_nodes, split_checks = encode_split(
            edges[split], nodes[split], reloaded
        )
        reports[split] = {
            "encoded_edges": int(len(encoded_edges)),
            "encoded_nodes": int(len(encoded_nodes)),
            "checks": split_checks,
            "all_checks_passed": all(split_checks.values()),
        }
    payload = {
        "fit_split": "train",
        "encoder_path": str(output),
        "categorical_vocab_sizes": {
            column: len(spec["vocab"])
            for column, spec in reloaded["categorical"].items()
        },
        "edge_feature_count": len(EDGE_FEATURE_COLUMNS),
        "node_feature_count": len(NODE_FEATURES),
        "encoder_checks": checks,
        "splits": reports,
        "all_checks_passed": all(checks.values())
        and all(report["all_checks_passed"] for report in reports.values()),
    }
    report_path = args.output.parent / "feature_report.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "all_checks_passed": payload["all_checks_passed"],
                "encoder_path": payload["encoder_path"],
                "categorical_vocab_sizes": payload["categorical_vocab_sizes"],
                "splits": {
                    split: {
                        "encoded_edges": report["encoded_edges"],
                        "encoded_nodes": report["encoded_nodes"],
                    }
                    for split, report in reports.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
