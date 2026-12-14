from __future__ import annotations

import ipaddress
from typing import Any

import pandas as pd

from .cleaning import REQUIRED_COLUMNS


def _invalid_ip(value: object) -> bool:
    if pd.isna(value):
        return True
    try:
        ipaddress.ip_address(str(value))
        return False
    except ValueError:
        return True


def validate_dataframe(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Return validation counts and examples. No rows are silently removed."""
    missing_required = sorted(REQUIRED_COLUMNS.difference(dataframe.columns))
    issues: dict[str, Any] = {"missing_required_columns": missing_required}
    for column in ("src_ip", "dst_ip"):
        if column in dataframe:
            invalid = dataframe[column].map(_invalid_ip)
            issues[f"invalid_{column}"] = {
                "count": int(invalid.sum()),
                "examples": dataframe.loc[invalid, column].head(10).astype("string").tolist(),
            }
    for column in ("duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "missed_bytes"):
        if column in dataframe:
            negative = dataframe[column].notna() & (dataframe[column] < 0)
            issues[f"negative_{column}"] = int(negative.sum())
    if "label" in dataframe:
        observed = sorted(str(value) for value in dataframe["label"].dropna().unique())
        issues["observed_labels"] = observed
        issues["unexpected_labels"] = [value for value in observed if value not in {"0", "1"}]
    if "label" in dataframe and "type" in dataframe:
        labels = dataframe["label"].astype("string")
        types = dataframe["type"].astype("string").str.strip().str.lower()
        is_zero = labels == "0"
        is_one = labels == "1"
        is_normal = types == "normal"
        mismatch = (is_zero & ~is_normal) | (is_one & is_normal)
        issues["label_type_mismatches"] = int(mismatch.sum())
    if "ts" in dataframe:
        issues["invalid_timestamps"] = int(dataframe["ts"].isna().sum())
    return issues
