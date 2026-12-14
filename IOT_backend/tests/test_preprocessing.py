"""Small, repeatable tests for the GraphShield preprocessing pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocessing.cleaning import (  # noqa: E402
    convert_data_types,
    handle_missing_values,
    remove_duplicates,
    standardize_columns,
)
from preprocessing.inspection import inspect_dataframe  # noqa: E402
from preprocessing.loader import load_csv_files, read_csv_file  # noqa: E402
from preprocessing.pipeline import run_cleaning_pipeline  # noqa: E402
from preprocessing.validation import validate_dataframe  # noqa: E402


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "TS": [1_554_198_358, 1_554_198_358, 1_554_198_359],
                "src IP": ["192.168.1.1", "192.168.1.1", "not_an_ip"],
                "dst_ip": ["192.168.1.2", "192.168.1.2", "192.168.1.2"],
                "src_bytes": ["100", "100", "0.0.0.0"],
                "duration": ["1.5", "1.5", "-1"],
                "proto": ["tcp", "tcp", "udp"],
                "label": [0, 0, 1],
                "type": ["normal", "normal", "attack"],
            }
        )

    def test_cleaning_functions(self) -> None:
        frame = standardize_columns(self.frame.copy())
        self.assertIn("src_ip", frame.columns)
        frame, missing = handle_missing_values(frame)
        self.assertEqual(missing["duration"]["count"], 0)
        frame, changes, invalid_values = convert_data_types(frame)
        self.assertTrue(str(frame["ts"].dtype).startswith("datetime64"))
        self.assertEqual(invalid_values["src_bytes"], 1)
        self.assertIn("src_bytes", changes)
        deduplicated, removed = remove_duplicates(frame)
        self.assertEqual(removed, 1)
        self.assertEqual(len(deduplicated), 2)

    def test_inspection_and_validation(self) -> None:
        summary = inspect_dataframe(self.frame)
        self.assertEqual(summary["shape"]["rows"], 3)
        frame, _, _ = convert_data_types(standardize_columns(self.frame.copy()))
        validation = validate_dataframe(frame)
        self.assertEqual(validation["invalid_src_ip"]["count"], 1)
        self.assertEqual(validation["negative_duration"], 1)

    def test_loader_and_pipeline_deduplicate_across_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_dir, clean_dir = root / "raw", root / "cleaned"
            raw_dir.mkdir()
            self.frame.to_csv(raw_dir / "sample.csv", index=False)
            loaded = read_csv_file(raw_dir / "sample.csv")
            self.assertEqual(len(loaded), 3)
            self.assertEqual(len(list(load_csv_files(raw_dir))), 1)
            report = run_cleaning_pipeline(raw_dir, clean_dir, chunksize=1)
            self.assertEqual(report["files"]["sample.csv"]["removed_duplicates"], 1)
            self.assertEqual(report["total_final_rows"], 2)
            output = clean_dir / "flows_clean.parquet"
            self.assertTrue(output.is_file())
            self.assertTrue((clean_dir / "cleaning_report.json").is_file())
            reloaded = pd.read_parquet(output)
            self.assertEqual(len(reloaded), 2)
            self.assertIn("source_file", reloaded.columns)
            self.assertEqual(set(reloaded["source_file"]), {"sample.csv"})


if __name__ == "__main__":
    unittest.main()
