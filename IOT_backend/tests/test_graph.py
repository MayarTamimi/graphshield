"""Tests for the GraphShield graph schema and construction pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graph.schema import (  # noqa: E402
    DEFAULT_WINDOW,
    EDGE_CATEGORICAL_FEATURES,
    EDGE_FEATURE_COLUMNS,
    EDGE_NUMERIC_FEATURES,
    FORBIDDEN_FEATURE_COLUMNS,
    NODE_BINARY_FEATURES,
    NODE_FEATURES,
    NODE_NUMERIC_FEATURES,
    is_excluded_ip,
    is_internal_ip,
)
from graph.edges import (  # noqa: E402
    EDGE_COLUMNS,
    aggregate_edges,
    build_edge_table,
)
from graph.nodes import (  # noqa: E402
    NODE_TABLE_COLUMNS,
    build_node_table,
    build_nodes,
    suspicious_devices,
)
from graph.features import (  # noqa: E402
    encode_edges,
    encode_nodes,
    encode_split,
    encoder_checks,
    fit_encoder,
    load_encoder,
    save_encoder,
)
from graph.pyg_export import (  # noqa: E402
    PYG_EDGE_FEATURE_NAMES,
    build_window_graph,
    export_split_graphs,
    graph_checks,
    safe_graph_filename,
)
from graph.builder import build_pipeline  # noqa: E402
from graph.windows import (  # noqa: E402
    assign_windows,
    summarize_windows,
    validate_windows,
    window_to_seconds,
)


class GraphSchemaTests(unittest.TestCase):
    def test_excluded_ips(self) -> None:
        for value in [
            "127.0.0.1",
            "192.168.1.255",
            "0.0.0.0",
            "255.255.255.255",
            "224.0.0.1",
            "not_an_ip",
            "::1",
        ]:
            self.assertTrue(is_excluded_ip(value), value)
        for value in ["192.168.1.30", "192.168.1.1", "8.8.8.8", "3.122.49.24"]:
            self.assertFalse(is_excluded_ip(value), value)

    def test_internal_ips(self) -> None:
        for value in ["192.168.1.30", "192.168.1.1", "192.168.1.152"]:
            self.assertTrue(is_internal_ip(value), value)
        for value in [
            "192.168.1.255",
            "192.168.2.5",
            "10.0.0.1",
            "8.8.8.8",
            "not_an_ip",
        ]:
            self.assertFalse(is_internal_ip(value), value)

    def test_feature_columns_do_not_leak_targets(self) -> None:
        features = set(EDGE_FEATURE_COLUMNS) | set(NODE_FEATURES)
        self.assertTrue(features.isdisjoint(FORBIDDEN_FEATURE_COLUMNS))
        self.assertNotIn("failed_connection_ratio", features)

    def test_feature_lists_are_unique_and_stable(self) -> None:
        for columns in [
            EDGE_NUMERIC_FEATURES,
            EDGE_CATEGORICAL_FEATURES,
            EDGE_FEATURE_COLUMNS,
            NODE_NUMERIC_FEATURES,
            NODE_BINARY_FEATURES,
            NODE_FEATURES,
        ]:
            self.assertEqual(len(columns), len(set(columns)))
        self.assertEqual(
            EDGE_CATEGORICAL_FEATURES, ("proto", "conn_state", "service")
        )
        self.assertEqual(NODE_BINARY_FEATURES, ("is_internal",))
        self.assertEqual(DEFAULT_WINDOW, "1h")

    def test_feature_counts(self) -> None:
        self.assertEqual(len(EDGE_NUMERIC_FEATURES), 12)
        self.assertEqual(len(EDGE_FEATURE_COLUMNS), 15)
        self.assertEqual(len(NODE_NUMERIC_FEATURES), 9)
        self.assertEqual(len(NODE_FEATURES), 10)


class GraphWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "ts": pd.to_datetime(
                    [
                        "2019-04-02 09:45:58+00:00",
                        "2019-04-02 09:59:59+00:00",
                        "2019-04-02 10:00:00+00:00",
                        "2019-04-02 10:15:00+00:00",
                    ],
                    utc=True,
                ),
                "source_file": ["Network_dataset_1.csv"] * 4,
                "src_ip": [
                    "192.168.1.30",
                    "192.168.1.31",
                    "192.168.1.30",
                    "8.8.8.8",
                ],
                "label": [0, 0, 1, 0],
            }
        )

    def test_window_to_seconds(self) -> None:
        self.assertEqual(window_to_seconds("1h"), 3600)
        self.assertEqual(window_to_seconds("30m"), 1800)
        self.assertEqual(window_to_seconds("5 minutes"), 300)
        self.assertEqual(window_to_seconds("2 days"), 172800)
        for value in ["0h", "1", "1 fortnight", "-5m"]:
            with self.assertRaises(ValueError):
                window_to_seconds(value)

    def test_assign_windows_aligns_and_formats(self) -> None:
        assigned = assign_windows(self.frame, split="train", window="1h")
        self.assertEqual(assigned["window_start"].nunique(), 2)
        self.assertEqual(
            assigned["window_key"].iloc[0],
            "train:Network_dataset_1.csv:2019-04-02T09:00:00Z",
        )
        self.assertEqual(
            assigned["window_key"].iloc[2],
            "train:Network_dataset_1.csv:2019-04-02T10:00:00Z",
        )
        with self.assertRaises(ValueError):
            assign_windows(self.frame, split="unknown", window="1h")

    def test_summarize_windows_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.parquet"
            self.frame.to_parquet(path, index=False)
            windows = summarize_windows(path, split="train", window="1h")
            self.assertEqual(len(windows), 2)
            first, second = windows.iloc[0], windows.iloc[1]
            self.assertEqual(int(first["row_count"]), 2)
            self.assertEqual(int(first["attack_flow_count"]), 0)
            self.assertEqual(int(first["attack_src_devices"]), 0)
            self.assertEqual(int(second["row_count"]), 2)
            self.assertEqual(int(second["attack_flow_count"]), 1)
            self.assertEqual(int(second["attack_src_devices"]), 1)
            self.assertEqual(
                set(windows["window_key"]),
                {
                    "train:Network_dataset_1.csv:2019-04-02T09:00:00Z",
                    "train:Network_dataset_1.csv:2019-04-02T10:00:00Z",
                },
            )

    def test_validate_windows_passes_and_detects_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.parquet"
            self.frame.to_parquet(path, index=False)
            windows = summarize_windows(path, split="train", window="1h")
        report = validate_windows({"train": windows}, window="1h")
        self.assertTrue(report["all_checks_passed"])
        self.assertEqual(report["windows_by_split"], {"train": 2})
        self.assertEqual(report["attack_windows_by_split"], {"train": 1})

        test_windows = windows.copy()
        test_windows["split"] = "test"
        test_windows["window_key"] = test_windows["window_key"].str.replace(
            "train:", "test:", regex=False
        )
        shared = validate_windows(
            {"train": windows, "test": test_windows}, window="1h"
        )
        self.assertTrue(shared["all_checks_passed"])
        self.assertEqual(shared["shared_source_windows_across_splits"], 2)
        self.assertEqual(shared["shared_source_windows_by_pair"], {"test|train": 2})

        broken = windows.copy()
        broken.loc[0, "row_count"] = 0
        broken.loc[1, "window_key"] = "wrong-key"
        broken_report = validate_windows({"train": broken}, window="1h")
        self.assertFalse(broken_report["checks"]["all_windows_nonempty"])
        self.assertFalse(broken_report["checks"]["window_keys_match_fields"])


class GraphEdgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.flows = pd.DataFrame(
            {
                "ts": pd.to_datetime(
                    [
                        "2019-04-02 09:10:00+00:00",
                        "2019-04-02 09:20:00+00:00",
                        "2019-04-02 09:30:00+00:00",
                        "2019-04-02 09:40:00+00:00",
                        "2019-04-02 09:45:00+00:00",
                        "2019-04-02 09:50:00+00:00",
                        "2019-04-02 10:05:00+00:00",
                    ],
                    utc=True,
                ),
                "source_file": ["Network_dataset_1.csv"] * 7,
                "src_ip": [
                    "192.168.1.30",
                    "192.168.1.30",
                    "192.168.1.30",
                    "192.168.1.30",
                    "127.0.0.1",
                    "fe80::1",
                    "192.168.1.31",
                ],
                "dst_ip": [
                    "8.8.8.8",
                    "8.8.8.8",
                    "8.8.8.8",
                    "192.168.1.30",
                    "192.168.1.30",
                    "ff02::16",
                    "8.8.8.8",
                ],
                "proto": ["tcp", "tcp", "tcp", "tcp", "tcp", "udp", "udp"],
                "conn_state": ["SF", "REJ", "REJ", "SF", "SF", "S0", "S0"],
                "service": ["http", "http", None, "http", None, None, None],
                "duration": [1.0, 3.0, 2.0, 1.0, 0.5, 0.1, 2.0],
                "src_bytes": [100, 300, 200, 10, 1, 2, 50],
                "dst_bytes": [200, 0, 100, 0, 0, 0, 60],
                "missed_bytes": [0, 0, 5, 0, 0, 0, 0],
                "src_pkts": [2, 4, 0, 1, 1, 1, 1],
                "dst_pkts": [3, 0, 1, 0, 0, 0, 1],
                "label": [0, 1, 1, 0, 0, 0, 0],
                "type": [
                    "normal",
                    "scanning",
                    "scanning",
                    "normal",
                    "normal",
                    "normal",
                    "normal",
                ],
            }
        )

    def test_aggregate_edges_filters_and_aggregates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.parquet"
            self.flows.to_parquet(path, index=False)
            frame, stats = aggregate_edges(path, split="train", window="1h")

        self.assertEqual(len(frame), 2)
        self.assertEqual(stats["input_flows"], 7)
        self.assertEqual(stats["kept_flows"], 4)
        self.assertEqual(stats["kept_edges"], 2)
        self.assertEqual(stats["windows"], 2)
        self.assertEqual(stats["dropped_excluded_edges"], 2)
        self.assertEqual(stats["dropped_excluded_flows"], 2)
        self.assertEqual(stats["dropped_self_loop_edges"], 1)
        self.assertEqual(stats["dropped_self_loop_flows"], 1)
        self.assertNotIn("label", frame.columns)
        self.assertNotIn("type", frame.columns)
        self.assertNotIn("failed_connection_ratio", frame.columns)

        first = frame.iloc[0]
        self.assertEqual(frame.loc[0, "window_key"], "train:Network_dataset_1.csv:2019-04-02T09:00:00Z")
        self.assertEqual(first["src_ip"], "192.168.1.30")
        self.assertEqual(first["dst_ip"], "8.8.8.8")
        self.assertEqual(int(first["flow_count"]), 3)
        self.assertEqual(first["src_bytes_sum"], 600.0)
        self.assertEqual(first["src_bytes_mean"], 200.0)
        self.assertEqual(first["dst_bytes_sum"], 300.0)
        self.assertEqual(first["dst_bytes_mean"], 100.0)
        self.assertEqual(first["src_pkts_sum"], 6.0)
        self.assertAlmostEqual(first["dst_pkts_mean"], 4 / 3)
        self.assertEqual(first["missed_bytes_sum"], 5.0)
        self.assertEqual(first["duration_mean"], 2.0)
        self.assertEqual(first["duration_max"], 3.0)
        self.assertEqual(first["proto"], "tcp")
        self.assertEqual(first["conn_state"], "REJ")
        self.assertEqual(first["service"], "http")
        self.assertEqual(int(first["edge_label"]), 1)
        self.assertEqual(first["edge_attack_type"], "scanning")

        second = frame.iloc[1]
        self.assertEqual(frame.loc[1, "window_key"], "train:Network_dataset_1.csv:2019-04-02T10:00:00Z")
        self.assertEqual(second["src_ip"], "192.168.1.31")
        self.assertEqual(int(second["flow_count"]), 1)
        self.assertEqual(second["proto"], "udp")
        self.assertEqual(second["conn_state"], "S0")
        self.assertEqual(second["service"], "missing")
        self.assertEqual(int(second["edge_label"]), 0)
        self.assertTrue(pd.isna(second["edge_attack_type"]))

    def test_build_edge_table_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.parquet"
            output = Path(directory) / "edges" / "train.parquet"
            self.flows.to_parquet(source, index=False)
            report = build_edge_table(source, output, split="train", window="1h")
            self.assertTrue(output.is_file())
            reloaded = pd.read_parquet(output)
        self.assertEqual(list(reloaded.columns), list(EDGE_COLUMNS))
        self.assertEqual(len(reloaded), 2)
        self.assertTrue(report["all_checks_passed"])
        for name, value in report["checks"].items():
            self.assertTrue(value, name)
        self.assertEqual(report["kept_edges"], 2)
        self.assertEqual(report["windows"], 2)


class GraphNodeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.flows = pd.DataFrame(
            {
                "ts": pd.to_datetime(
                    [
                        "2019-04-02 09:10:00+00:00",
                        "2019-04-02 09:20:00+00:00",
                        "2019-04-02 09:25:00+00:00",
                        "2019-04-02 09:30:00+00:00",
                        "2019-04-02 09:35:00+00:00",
                        "2019-04-02 10:05:00+00:00",
                    ],
                    utc=True,
                ),
                "source_file": ["Network_dataset_1.csv"] * 6,
                "src_ip": [
                    "192.168.1.30",
                    "192.168.1.30",
                    "8.8.8.8",
                    "192.168.1.40",
                    "192.168.1.41",
                    "192.168.1.41",
                ],
                "dst_ip": [
                    "8.8.8.8",
                    "8.8.8.8",
                    "192.168.1.40",
                    "192.168.1.41",
                    "192.168.1.30",
                    "8.8.8.8",
                ],
                "proto": ["tcp"] * 6,
                "conn_state": ["SF"] * 6,
                "service": ["http"] * 6,
                "duration": [2.0, 4.0, 1.0, 0.5, 1.0, 1.0],
                "src_bytes": [100, 300, 50, 10, 20, 70],
                "dst_bytes": [200, 0, 10, 5, 30, 80],
                "missed_bytes": [0, 0, 0, 0, 0, 0],
                "src_pkts": [3, 5, 1, 1, 1, 2],
                "dst_pkts": [4, 0, 1, 1, 2, 3],
                "label": [1, 1, 0, 0, 1, 0],
                "type": [
                    "scanning",
                    "scanning",
                    "normal",
                    "normal",
                    "ddos",
                    "normal",
                ],
            }
        )

    def _nodes(self) -> pd.DataFrame:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.parquet"
            self.flows.to_parquet(path, index=False)
            edges, _ = aggregate_edges(path, split="train", window="1h")
        return build_nodes(edges, split="train")

    def test_suspicious_label_ignores_victims_and_repliers(self) -> None:
        nodes = self._nodes()
        self.assertEqual(len(nodes), 6)
        keys = {
            (row["window_start_iso"], row["ip"]): row
            for _, row in nodes.iterrows()
        }
        first_window = "2019-04-02T09:00:00Z"
        second_window = "2019-04-02T10:00:00Z"
        self.assertEqual(int(keys[(first_window, "192.168.1.30")]["y"]), 1)
        self.assertEqual(
            keys[(first_window, "192.168.1.30")]["attack_type"], "scanning"
        )
        # 192.168.1.41 sent a single attack-labelled reply, so it stays Normal.
        for ip in ["8.8.8.8", "192.168.1.40", "192.168.1.41"]:
            row = keys[(first_window, ip)]
            self.assertEqual(int(row["y"]), 0)
            self.assertTrue(pd.isna(row["attack_type"]))
        second = keys[(second_window, "192.168.1.41")]
        self.assertEqual(int(second["y"]), 0)
        self.assertTrue(pd.isna(second["attack_type"]))

    def test_label_rule_thresholds(self) -> None:
        rows = [
            # ip, flows, attack flows, expected
            ("192.168.1.30", 500, 1, True),  # documented attacker
            ("192.168.1.31", 50, 0, False),  # documented attacker, no attack sent
            ("192.168.1.195", 9, 9, False),  # victim replying: too few flows
            ("192.168.1.194", 100, 49, False),  # below half of outgoing flows
            ("192.168.1.190", 20, 10, True),  # exactly on both thresholds
            ("192.168.1.193", 9574, 9541, True),  # compromised (backdoor)
        ]
        edges = pd.DataFrame(
            {
                "window_key": "train:f.csv:2019-04-02T09:00:00Z",
                "src_ip": [row[0] for row in rows],
                "flow_count": [row[1] for row in rows],
                "attack_flow_count": [row[2] for row in rows],
            }
        )
        flagged = set(suspicious_devices(edges)["ip"])
        self.assertEqual(flagged, {row[0] for row in rows if row[3]})

    def test_label_rule_sums_all_outgoing_edges(self) -> None:
        edges = pd.DataFrame(
            {
                "window_key": "train:f.csv:2019-04-02T09:00:00Z",
                "src_ip": ["192.168.1.193"] * 2,
                "dst_ip": ["192.168.1.33", "192.168.1.1"],
                "flow_count": [12, 30],
                "attack_flow_count": [12, 0],
            }
        )
        self.assertTrue(suspicious_devices(edges).empty)

    def test_node_features_and_indexes(self) -> None:
        nodes = self._nodes()
        for _, group in nodes.groupby("window_key"):
            self.assertEqual(
                list(group["node_index"]), list(range(len(group)))
            )
        first = nodes.loc[
            (nodes["window_key"].str.endswith("09:00:00Z"))
            & (nodes["ip"] == "192.168.1.30")
        ].iloc[0]
        self.assertEqual(first["node_index"], 0)
        self.assertEqual(int(first["in_degree"]), 1)
        self.assertEqual(int(first["out_degree"]), 1)
        self.assertEqual(int(first["unique_peers"]), 2)
        self.assertEqual(int(first["flow_count"]), 3)
        self.assertEqual(first["src_bytes_total"], 400.0)
        self.assertEqual(first["dst_bytes_total"], 30.0)
        self.assertEqual(first["src_pkts_total"], 8.0)
        self.assertEqual(first["dst_pkts_total"], 2.0)
        self.assertAlmostEqual(first["mean_duration"], 7 / 3)
        self.assertEqual(int(first["is_internal"]), 1)

        external = nodes.loc[
            (nodes["window_key"].str.endswith("09:00:00Z"))
            & (nodes["ip"] == "8.8.8.8")
        ].iloc[0]
        self.assertEqual(int(external["is_internal"]), 0)
        self.assertEqual(int(external["flow_count"]), 3)
        self.assertAlmostEqual(external["mean_duration"], 7 / 3)

    def test_build_node_table_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.parquet"
            edge_path = Path(directory) / "edges" / "train.parquet"
            output = Path(directory) / "nodes" / "train.parquet"
            self.flows.to_parquet(source, index=False)
            build_edge_table(source, edge_path, split="train", window="1h")
            report = build_node_table(edge_path, output, split="train")
            self.assertTrue(output.is_file())
            reloaded = pd.read_parquet(output)
        self.assertEqual(list(reloaded.columns), list(NODE_TABLE_COLUMNS))
        self.assertTrue(report["all_checks_passed"])
        for name, value in report["checks"].items():
            self.assertTrue(value, name)
        self.assertEqual(report["nodes"], 6)
        self.assertEqual(report["windows"], 2)
        self.assertEqual(report["internal_nodes"], 4)
        self.assertEqual(report["suspicious_nodes"], 1)
        self.assertEqual(report["suspicious_internal_nodes"], 1)
        self.assertEqual(report["suspicious_by_ip"], {"192.168.1.30": 1})
        self.assertEqual(report["attack_windows"], 1)

    def test_build_nodes_rejects_missing_columns(self) -> None:
        with self.assertRaises(ValueError):
            build_nodes(pd.DataFrame({"split": ["train"]}), split="train")
        with self.assertRaises(ValueError):
            build_nodes(self.flows, split="unknown")


class GraphFeatureTests(unittest.TestCase):
    def _edges(self, rows: list[tuple[int, str, str, str | None]], split: str) -> pd.DataFrame:
        records = []
        for row_index, (flow_count, proto, conn_state, service) in enumerate(rows):
            record: dict[str, object] = {"split": split}
            for position, column in enumerate(EDGE_NUMERIC_FEATURES):
                if column == "flow_count":
                    record[column] = float(flow_count)
                else:
                    record[column] = float((row_index + 1) * (position + 2))
            record["proto"] = proto
            record["conn_state"] = conn_state
            record["service"] = service
            records.append(record)
        return pd.DataFrame(records)

    def _nodes(self, counts: list[int], split: str) -> pd.DataFrame:
        records = []
        for row_index, count in enumerate(counts):
            record: dict[str, object] = {"split": split}
            for position, column in enumerate(NODE_NUMERIC_FEATURES):
                if column == "in_degree":
                    record[column] = float(count)
                else:
                    record[column] = float((row_index + 1) * (position + 1))
            record["is_internal"] = float(row_index % 2)
            records.append(record)
        return pd.DataFrame(records)

    def test_fit_encoder_uses_train_only(self) -> None:
        train_edges = self._edges(
            [
                (1, "tcp", "SF", "http"),
                (2, "tcp", "REJ", "http"),
                (3, "udp", "S0", None),
                (4, "udp", "SF", "dns"),
            ],
            "train",
        )
        train_nodes = self._nodes([1, 2, 3, 4], "train")
        encoder = fit_encoder(train_edges, train_nodes)
        self.assertTrue(all(encoder_checks(encoder).values()))
        self.assertEqual(encoder["categorical"]["proto"]["vocab"], ["other", "tcp", "udp"])
        self.assertEqual(
            encoder["categorical"]["service"]["vocab"],
            ["other", "dns", "http", "missing"],
        )
        self.assertEqual(encoder["fitted_edges"], 4)
        self.assertEqual(encoder["fitted_nodes"], 4)

        test_edges = self._edges(
            [(10, "icmp", "SF", "ssh"), (20, "tcp", "S0", None)], "test"
        )
        test_nodes = self._nodes([10, 20], "test")
        encoded_edges = encode_edges(test_edges, encoder)
        encoded_nodes = encode_nodes(test_nodes, encoder)
        self.assertEqual(list(encoded_edges.columns), list(EDGE_FEATURE_COLUMNS))
        self.assertEqual(list(encoded_nodes.columns), list(NODE_FEATURES))
        self.assertTrue(encoded_edges.index.equals(test_edges.index))
        self.assertTrue(encoded_nodes.index.equals(test_nodes.index))
        self.assertEqual(int(encoded_edges.loc[0, "proto"]), 0)
        self.assertEqual(int(encoded_edges.loc[1, "proto"]), 1)
        self.assertEqual(int(encoded_edges.loc[0, "service"]), 0)
        self.assertEqual(int(encoded_edges.loc[1, "service"]), 3)

        train_encoded = encode_edges(train_edges, encoder)
        for column in EDGE_NUMERIC_FEATURES:
            values = train_encoded[column]
            self.assertAlmostEqual(values.mean(), 0.0, places=9)
            self.assertAlmostEqual(values.std(ddof=0), 1.0, places=9)
        train_nodes_encoded = encode_nodes(train_nodes, encoder)
        for column in NODE_NUMERIC_FEATURES:
            values = train_nodes_encoded[column]
            self.assertAlmostEqual(values.mean(), 0.0, places=9)
            self.assertAlmostEqual(values.std(ddof=0), 1.0, places=9)

    def test_constant_feature_uses_unit_std(self) -> None:
        edges = self._edges(
            [(5, "tcp", "SF", "http")] * 3,
            "train",
        )
        nodes = self._nodes([2, 2, 2], "train")
        encoder = fit_encoder(edges, nodes)
        self.assertEqual(encoder["edge_numeric"]["flow_count"]["std"], 1.0)
        self.assertEqual(encoder["node_numeric"]["in_degree"]["std"], 1.0)
        encoded_edges = encode_edges(edges, encoder)
        self.assertTrue((encoded_edges["flow_count"] == 0.0).all())
        encoded_nodes = encode_nodes(nodes, encoder)
        self.assertTrue((encoded_nodes["in_degree"] == 0.0).all())

    def test_fit_encoder_rejects_non_train_or_empty(self) -> None:
        train_edges = self._edges([(1, "tcp", "SF", "http")], "train")
        train_nodes = self._nodes([1], "train")
        test_edges = self._edges([(1, "tcp", "SF", "http")], "test")
        test_nodes = self._nodes([1], "test")
        with self.assertRaises(ValueError):
            fit_encoder(test_edges, test_nodes)
        with self.assertRaises(ValueError):
            fit_encoder(train_edges, test_nodes)
        with self.assertRaises(ValueError):
            fit_encoder(train_edges, train_nodes, fit_split="val")
        with self.assertRaises(ValueError):
            fit_encoder(train_edges.iloc[0:0], train_nodes)
        with self.assertRaises(ValueError):
            fit_encoder(train_edges, train_nodes.iloc[0:0])

    def test_encoder_roundtrip_and_validation(self) -> None:
        encoder = fit_encoder(
            self._edges([(1, "tcp", "SF", "http")], "train"),
            self._nodes([1], "train"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "encoders.json"
            save_encoder(encoder, path)
            reloaded = load_encoder(path)
            self.assertEqual(reloaded, encoder)
            broken = dict(reloaded)
            broken["version"] = 99
            broken_path = Path(directory) / "broken.json"
            save_encoder(broken, broken_path)
            with self.assertRaises(ValueError):
                load_encoder(broken_path)
            with self.assertRaises(FileNotFoundError):
                load_encoder(Path(directory) / "missing.json")

    def test_encode_requires_feature_columns(self) -> None:
        encoder = fit_encoder(
            self._edges([(1, "tcp", "SF", "http")], "train"),
            self._nodes([1], "train"),
        )
        with self.assertRaises(ValueError):
            encode_edges(pd.DataFrame({"proto": ["tcp"]}), encoder)
        with self.assertRaises(ValueError):
            encode_nodes(pd.DataFrame({"is_internal": [1]}), encoder)


def _pipeline_flows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": pd.to_datetime(
                [
                    "2019-04-02 09:10:00+00:00",
                    "2019-04-02 09:20:00+00:00",
                    "2019-04-02 09:25:00+00:00",
                    "2019-04-02 09:30:00+00:00",
                    "2019-04-02 09:35:00+00:00",
                    "2019-04-02 10:05:00+00:00",
                    "2019-04-02 10:15:00+00:00",
                ],
                utc=True,
            ),
            "source_file": ["Network_dataset_1.csv"] * 7,
            "src_ip": [
                "192.168.1.30",
                "192.168.1.30",
                "8.8.8.8",
                "192.168.1.40",
                "192.168.1.41",
                "192.168.1.41",
                "192.168.1.30",
            ],
            "dst_ip": [
                "8.8.8.8",
                "8.8.8.8",
                "192.168.1.40",
                "192.168.1.41",
                "192.168.1.30",
                "8.8.8.8",
                "192.168.1.40",
            ],
            "proto": ["tcp", "tcp", "tcp", "udp", "tcp", "udp", "tcp"],
            "conn_state": ["SF", "REJ", "SF", "SF", "SF", "S0", "SF"],
            "service": ["http", "http", "http", None, "ssh", None, "http"],
            "duration": [2.0, 4.0, 1.0, 0.5, 1.0, 1.0, 2.0],
            "src_bytes": [100, 300, 50, 10, 20, 70, 40],
            "dst_bytes": [200, 0, 10, 5, 30, 80, 60],
            "missed_bytes": [0, 0, 0, 0, 0, 0, 0],
            "src_pkts": [3, 5, 1, 1, 1, 2, 2],
            "dst_pkts": [4, 0, 1, 1, 2, 3, 2],
            "label": [1, 1, 0, 0, 1, 0, 0],
            "type": [
                "scanning",
                "scanning",
                "normal",
                "normal",
                "ddos",
                "normal",
                "normal",
            ],
        }
    )


class GraphExportTests(unittest.TestCase):
    def _tables(self):
        flows = _pipeline_flows()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "train.parquet"
            edge_path = root / "edges" / "train.parquet"
            node_path = root / "nodes" / "train.parquet"
            flows.to_parquet(source, index=False)
            build_edge_table(source, edge_path, split="train", window="1h")
            build_node_table(edge_path, node_path, split="train")
            edges = pd.read_parquet(edge_path)
            nodes = pd.read_parquet(node_path)
        encoder = fit_encoder(edges, nodes)
        encoded_edges, encoded_nodes, _ = encode_split(edges, nodes, encoder)
        return nodes, edges, encoded_nodes, encoded_edges

    def test_safe_graph_filename(self) -> None:
        name = safe_graph_filename(
            "train:Network_dataset_1.csv:2019-04-02T09:00:00Z"
        )
        self.assertEqual(name, "Network_dataset_1__2019-04-02T09-00-00Z.pt")
        self.assertNotIn(":", name)
        self.assertFalse(name.lower().endswith(".csv"))
        with self.assertRaises(ValueError):
            safe_graph_filename("missing-parts")
        with self.assertRaises(ValueError):
            safe_graph_filename("train:bad/name.csv:2019-04-02T09:00:00Z")

    def test_build_window_graph_and_checks(self) -> None:
        nodes, edges, encoded_nodes, encoded_edges = self._tables()
        window_key = sorted(nodes["window_key"].unique())[0]
        node_index = nodes.index[nodes["window_key"] == window_key]
        edge_index = edges.index[edges["window_key"] == window_key]
        nodes_window = nodes.loc[node_index].reset_index(drop=True)
        edges_window = edges.loc[edge_index].reset_index(drop=True)
        data = build_window_graph(
            window_key=window_key,
            split="train",
            nodes=nodes_window,
            edges=edges_window,
            node_features=encoded_nodes.loc[node_index].reset_index(drop=True),
            edge_features=encoded_edges.loc[edge_index].reset_index(drop=True),
        )
        self.assertIsInstance(data, Data)
        edge_count = len(edges_window)
        self.assertEqual(tuple(data.x.shape), (len(nodes_window), 10))
        self.assertEqual(tuple(data.edge_index.shape), (2, 2 * edge_count))
        self.assertEqual(
            tuple(data.edge_attr.shape),
            (2 * edge_count, len(PYG_EDGE_FEATURE_NAMES)),
        )
        self.assertTrue(
            (data.edge_attr[:edge_count, -1] == 0).all()
            and (data.edge_attr[edge_count:, -1] == 1).all()
        )
        self.assertTrue(
            torch.equal(data.edge_index[:, edge_count:], data.edge_index[:, :edge_count].flip(0))
        )
        self.assertTrue(torch.equal(data.edge_label[:edge_count], data.edge_label[edge_count:]))
        self.assertEqual(data.window_key, window_key)
        checks = graph_checks(
            data, nodes=nodes_window, edges=edges_window, window_key=window_key
        )
        self.assertTrue(all(checks.values()), checks)
        for value in data.attack_type:
            self.assertIsInstance(value, str)

    def test_build_window_graph_rejects_bad_inputs(self) -> None:
        nodes, edges, encoded_nodes, encoded_edges = self._tables()
        window_key = sorted(nodes["window_key"].unique())[0]
        node_index = nodes.index[nodes["window_key"] == window_key]
        edge_index = edges.index[edges["window_key"] == window_key]
        nodes_window = nodes.loc[node_index].reset_index(drop=True)
        edges_window = edges.loc[edge_index].reset_index(drop=True)
        node_features = encoded_nodes.loc[node_index].reset_index(drop=True)
        edge_features = encoded_edges.loc[edge_index].reset_index(drop=True)
        with self.assertRaises(ValueError):
            build_window_graph(
                window_key=window_key,
                split="train",
                nodes=nodes_window,
                edges=edges_window,
                node_features=node_features,
                edge_features=edge_features.iloc[1:],
            )
        nodes_subset = nodes_window.iloc[1:].copy()
        nodes_subset["node_index"] = range(len(nodes_subset))
        nodes_subset = nodes_subset.reset_index(drop=True)
        with self.assertRaises(ValueError):
            build_window_graph(
                window_key=window_key,
                split="train",
                nodes=nodes_subset,
                edges=edges_window,
                node_features=node_features.iloc[1:].reset_index(drop=True),
                edge_features=edge_features,
            )

    def test_export_split_graphs_clears_stale_files(self) -> None:
        nodes, edges, encoded_nodes, encoded_edges = self._tables()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pyg" / "train"
            output.mkdir(parents=True)
            stale = output / "stale.pt"
            stale.write_text("old", encoding="utf-8")
            report = export_split_graphs(
                split="train",
                nodes=nodes,
                edges=edges,
                node_features=encoded_nodes,
                edge_features=encoded_edges,
                output_dir=output,
            )
            self.assertFalse(stale.exists())
            self.assertTrue(report["all_checks_passed"], report["checks"])
            self.assertEqual(report["graphs"], 2)
            self.assertEqual(report["nodes"], len(nodes))
            self.assertEqual(report["directed_edges"], len(edges))
            self.assertEqual(report["edges_with_reverse"], 2 * len(edges))
            self.assertEqual(report["suspicious_nodes"], 1)
            self.assertEqual(report["graphs_with_suspicious"], 1)
            files = sorted(path.name for path in output.glob("*.pt"))
            self.assertEqual(len(files), 2)
            for entry in report["graph_entries"]:
                self.assertTrue(entry["checks_passed"])
                loaded = torch.load(output / entry["filename"], weights_only=False)
                self.assertIsInstance(loaded, Data)
                self.assertEqual(int(loaded.num_nodes), entry["num_nodes"])
                self.assertEqual(int(loaded.y.sum()), entry["suspicious_nodes"])


class GraphBuilderTests(unittest.TestCase):
    def test_build_pipeline_end_to_end(self) -> None:
        flows = _pipeline_flows()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            splits_dir = root / "splits"
            splits_dir.mkdir()
            for split in ["train", "val", "test"]:
                flows.to_parquet(splits_dir / f"{split}.parquet", index=False)
            output_dir = root / "graphs"
            summary = build_pipeline(splits_dir, output_dir, window="1h")
            self.assertTrue(summary["all_checks_passed"])
            manifest_path = output_dir / "graph_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertTrue(manifest["all_checks_passed"])
            self.assertEqual(len(manifest["graphs"]), 6)
            for split in ["train", "val", "test"]:
                self.assertEqual(manifest["splits"][split]["graphs"], 2)
                self.assertEqual(manifest["splits"][split]["nodes"], 8)
                self.assertEqual(manifest["splits"][split]["directed_edges"], 6)
                self.assertEqual(
                    manifest["splits"][split]["graphs_with_suspicious"], 1
                )
            for entry in manifest["graphs"]:
                graph_path = output_dir / entry["relative_path"]
                self.assertTrue(graph_path.is_file(), graph_path)
                self.assertNotIn(":", graph_path.name)
                loaded = torch.load(graph_path, weights_only=False)
                self.assertIsInstance(loaded, Data)
                self.assertEqual(loaded.window_key, entry["window_key"])
                self.assertEqual(loaded.x.shape[0], entry["num_nodes"])
                self.assertEqual(loaded.x.shape[1], 10)
                self.assertEqual(loaded.edge_attr.shape[1], 16)
                self.assertTrue(torch.isfinite(loaded.x).all())
                self.assertTrue(torch.isfinite(loaded.edge_attr).all())
            for name in [
                "encoders.json",
                "feature_report.json",
                "graph_manifest.json",
                "pipeline_report.json",
                "edge_tables/edge_report.json",
                "node_tables/node_report.json",
            ]:
                self.assertTrue((output_dir / name).is_file(), name)
            encoder = json.loads(
                (output_dir / "encoders.json").read_text(encoding="utf-8")
            )
            self.assertEqual(encoder["fit_split"], "train")

    def test_build_pipeline_requires_all_splits(self) -> None:
        flows = _pipeline_flows()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            splits_dir = root / "splits"
            splits_dir.mkdir()
            flows.to_parquet(splits_dir / "train.parquet", index=False)
            with self.assertRaises(FileNotFoundError):
                build_pipeline(splits_dir, root / "graphs")


if __name__ == "__main__":
    unittest.main()
