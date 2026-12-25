"""Tests for window-level train/validation/test splitting."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from splitting.assign import (  # noqa: E402
    assign_campaigns,
    merge_campaigns,
)
from splitting.segments import build_segments  # noqa: E402
from splitting.split import run_split  # noqa: E402


class CampaignAssignmentTests(unittest.TestCase):
    def test_merge_bridges_touching_cross_file_campaigns(self) -> None:
        segments = [
            {
                "segment_id": "f1:injection:1",
                "source_file": "f1",
                "type": "injection",
                "label": 1,
                "t_start": "2019-04-25T05:49:00+00:00",
                "t_end": "2019-04-25T07:05:29+00:00",
            },
            {
                "segment_id": "f2:injection:1",
                "source_file": "f2",
                "type": "injection",
                "label": 1,
                "t_start": "2019-04-25T07:05:29+00:00",
                "t_end": "2019-04-25T10:14:00+00:00",
            },
            {
                "segment_id": "f1:dos:1",
                "source_file": "f1",
                "type": "dos",
                "label": 1,
                "t_start": "2019-04-25T00:50:00+00:00",
                "t_end": "2019-04-25T02:50:00+00:00",
            },
            {
                "segment_id": "f2:dos:1",
                "source_file": "f2",
                "type": "dos",
                "label": 1,
                "t_start": "2019-04-25T14:48:00+00:00",
                "t_end": "2019-04-25T17:02:00+00:00",
            },
            {
                "segment_id": "f1:normal:1",
                "source_file": "f1",
                "type": "normal",
                "label": 0,
                "t_start": "2019-04-25T00:00:00+00:00",
                "t_end": "2019-04-25T01:00:00+00:00",
            },
        ]
        campaigns = merge_campaigns(segments)
        by_type: dict[str, list[dict]] = {}
        for campaign in campaigns:
            by_type.setdefault(campaign["type"], []).append(campaign)

        self.assertEqual(set(by_type), {"injection", "dos"})
        self.assertEqual(len(by_type["injection"]), 1)
        injection = by_type["injection"][0]
        self.assertTrue(injection["is_cross_file"])
        self.assertEqual(injection["source_files"], ["f1", "f2"])
        self.assertEqual(
            injection["segment_ids"], ["f1:injection:1", "f2:injection:1"]
        )
        self.assertEqual(len(by_type["dos"]), 2)

        assigned = assign_campaigns(campaigns, val_fraction=0.15)
        tiers = {item["campaign_id"]: item["tier"] for item in assigned}
        self.assertEqual(tiers["injection:1"], "test")
        self.assertEqual(tiers["dos:1"], "train")
        self.assertEqual(tiers["dos:2"], "test")

    def test_three_campaigns_use_val_middle(self) -> None:
        campaigns = [
            {
                "campaign_id": f"scan:{index}",
                "type": "scan",
                "label": 1,
                "t_start": f"2019-04-2{index}T00:00:00+00:00",
                "t_end": f"2019-04-2{index}T01:00:00+00:00",
                "source_files": [f"f{index}"],
                "segment_ids": [f"f{index}:scan:1"],
                "n_segments": 1,
                "is_cross_file": False,
            }
            for index in (1, 2, 3)
        ]
        assigned = assign_campaigns(campaigns)
        self.assertEqual([item["tier"] for item in assigned], ["train", "val", "test"])


class WindowSplitIntegrationTests(unittest.TestCase):
    def _build_flows(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        baseline_file = "Network_dataset_1.csv"
        for hour in range(20):
            stamp = pd.Timestamp("2019-01-01T00:00:00+00:00") + pd.Timedelta(
                hours=hour, minutes=10
            )
            rows.append(
                {
                    "ts": stamp,
                    "source_file": baseline_file,
                    "type": "normal",
                    "label": 0,
                }
            )

        rows.extend(
            [
                {
                    "ts": pd.Timestamp("2019-01-02T02:10:00+00:00"),
                    "source_file": baseline_file,
                    "type": "alpha",
                    "label": 1,
                },
                {
                    "ts": pd.Timestamp("2019-01-02T02:15:00+00:00"),
                    "source_file": baseline_file,
                    "type": "normal",
                    "label": 0,
                },
                {
                    "ts": pd.Timestamp("2019-01-02T03:10:00+00:00"),
                    "source_file": baseline_file,
                    "type": "alpha",
                    "label": 1,
                },
                {
                    "ts": pd.Timestamp("2019-01-02T03:15:00+00:00"),
                    "source_file": baseline_file,
                    "type": "normal",
                    "label": 0,
                },
                {
                    "ts": pd.Timestamp("2019-01-05T00:10:00+00:00"),
                    "source_file": "Network_dataset_2.csv",
                    "type": "alpha",
                    "label": 1,
                },
                {
                    "ts": pd.Timestamp("2019-01-05T00:20:00+00:00"),
                    "source_file": "Network_dataset_2.csv",
                    "type": "normal",
                    "label": 0,
                },
                {
                    "ts": pd.Timestamp("2019-01-06T05:10:00+00:00"),
                    "source_file": "Network_dataset_2.csv",
                    "type": "beta",
                    "label": 1,
                },
                {
                    "ts": pd.Timestamp("2019-01-06T05:20:00+00:00"),
                    "source_file": "Network_dataset_2.csv",
                    "type": "normal",
                    "label": 0,
                },
                {
                    "ts": pd.Timestamp("2019-01-06T05:50:00+00:00"),
                    "source_file": "Network_dataset_2.csv",
                    "type": "beta",
                    "label": 1,
                },
                {
                    "ts": pd.Timestamp("2019-01-06T05:50:00+00:00"),
                    "source_file": "Network_dataset_3.csv",
                    "type": "beta",
                    "label": 1,
                },
                {
                    "ts": pd.Timestamp("2019-01-06T05:20:00+00:00"),
                    "source_file": "Network_dataset_3.csv",
                    "type": "normal",
                    "label": 0,
                },
                {
                    "ts": pd.Timestamp("2019-01-06T06:10:00+00:00"),
                    "source_file": "Network_dataset_3.csv",
                    "type": "beta",
                    "label": 1,
                },
                {
                    "ts": pd.Timestamp("2019-01-06T06:20:00+00:00"),
                    "source_file": "Network_dataset_3.csv",
                    "type": "normal",
                    "label": 0,
                },
            ]
        )
        return pd.DataFrame(rows)

    def test_window_split_preserves_continuous_campaigns_and_gap(self) -> None:
        frame = self._build_flows()
        with tempfile.TemporaryDirectory() as temporary_dir:
            temporary = Path(temporary_dir)
            flows_path = temporary / "flows.parquet"
            manifest_path = temporary / "split_manifest.json"
            output_dir = temporary / "splits"
            frame.to_parquet(flows_path, index=False)
            build_segments(
                flows_path, gap_threshold="6 hours", output_path=manifest_path
            )

            report = run_split(
                flows_path,
                manifest_path,
                output_dir,
                window="1h",
                gap="1 hour",
                val_fraction=0.15,
                bridge_gap="10 minutes",
            )

            self.assertTrue(report["all_checks_passed"], report["coverage_checks"])
            report_path = output_dir / "split_report.json"
            self.assertTrue(report_path.is_file())
            written_report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(written_report["all_checks_passed"])
            self.assertEqual(written_report["total_windows"], 26)
            self.assertEqual(report["total_windows"], 26)
            self.assertEqual(report["assigned_windows"], 24)
            self.assertEqual(report["dropped_windows_count"], 2)
            self.assertEqual(report["dropped_rows"], 2)
            self.assertEqual(report["total_rows"], len(frame))
            self.assertEqual(report["final_rows"], len(frame) - 2)
            self.assertEqual(
                {item["reason"] for item in report["dropped_windows"]},
                {"gap between baseline normal blocks"},
            )

            splits = report["splits"]
            self.assertEqual(splits["train"]["windows"], 15)
            self.assertEqual(splits["train"]["rows"], 16)
            self.assertEqual(splits["val"]["windows"], 4)
            self.assertEqual(splits["val"]["rows"], 5)
            self.assertEqual(splits["test"]["windows"], 5)
            self.assertEqual(splits["test"]["rows"], 10)
            self.assertEqual(
                sum(splits[name]["rows"] for name in ("train", "val", "test")),
                report["final_rows"],
            )

            self.assertGreaterEqual(report["min_gaps_seconds"]["train_test_seconds"], 3600)
            self.assertGreaterEqual(report["min_gaps_seconds"]["val_test_seconds"], 3600)

            campaigns = {item["campaign_id"]: item for item in report["campaigns"]}
            self.assertEqual(campaigns["alpha:1"]["tier"], "train")
            self.assertEqual(
                campaigns["alpha:1"]["window_counts"], {"train": 1, "val": 1}
            )
            self.assertEqual(campaigns["alpha:2"]["tier"], "test")
            self.assertEqual(campaigns["alpha:2"]["window_counts"], {"test": 1})
            beta = campaigns["beta:1"]
            self.assertTrue(beta["is_cross_file"])
            self.assertEqual(beta["tier"], "test")
            self.assertEqual(beta["source_files"], ["Network_dataset_2.csv", "Network_dataset_3.csv"])
            self.assertEqual(beta["window_counts"], {"test": 3})

            assignment = {
                (item["source_file"], item["window_start"]): item["split"]
                for item in report["window_assignments"]
            }
            self.assertEqual(
                assignment[("Network_dataset_1.csv", "2019-01-02T02:00:00+00:00")],
                "train",
            )
            self.assertEqual(
                assignment[("Network_dataset_1.csv", "2019-01-02T03:00:00+00:00")],
                "val",
            )
            self.assertEqual(
                assignment[("Network_dataset_1.csv", "2019-01-01T14:00:00+00:00")],
                "DROP",
            )
            self.assertEqual(
                assignment[("Network_dataset_1.csv", "2019-01-01T19:00:00+00:00")],
                "test",
            )
            self.assertEqual(
                assignment[("Network_dataset_2.csv", "2019-01-06T05:00:00+00:00")],
                "test",
            )
            self.assertEqual(
                assignment[("Network_dataset_3.csv", "2019-01-06T05:00:00+00:00")],
                "test",
            )
            self.assertEqual(
                assignment[("Network_dataset_3.csv", "2019-01-06T06:00:00+00:00")],
                "test",
            )

            for split in ("train", "val", "test"):
                split_path = output_dir / f"{split}.parquet"
                self.assertTrue(split_path.is_file())
                written = pd.read_parquet(split_path)
                self.assertEqual(set(written.columns), set(frame.columns))
                self.assertEqual(len(written), splits[split]["rows"])


if __name__ == "__main__":
    unittest.main()
