from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


NUMERIC_COLUMNS = {
    "src_port", "dst_port", "duration", "src_bytes", "dst_bytes", "missed_bytes",
    "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes", "dns_qclass", "dns_qtype",
    "dns_rcode", "http_trans_depth", "http_request_body_len", "http_response_body_len",
    "http_status_code", "label",
}
IP_COLUMNS = {"src_ip", "dst_ip"}
REQUIRED_COLUMNS = {"ts", "src_ip", "dst_ip", "label", "type"}
MISSING_SENTINELS = {"", "-", "null", "none", "nan", "n/a"}


def standardize_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    renamed = {
        column: re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", column.strip().lower())).strip("_")
        for column in dataframe.columns
    }
    if len(set(renamed.values())) != len(renamed):
        raise ValueError("Column normalization would create duplicate column names.")
    return dataframe.rename(columns=renamed, copy=False)


def remove_duplicates(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    duplicate_count = int(dataframe.duplicated(keep="first").sum())
    return dataframe.drop_duplicates(ignore_index=True), duplicate_count


def handle_missing_values(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float | int]]]:
    for column in dataframe.select_dtypes(include=["object", "string"]).columns:
        normalized = dataframe[column].astype("string").str.strip()
        dataframe[column] = normalized.mask(normalized.str.lower().isin(MISSING_SENTINELS), pd.NA)
    missing = dataframe.isna().sum()
    total_rows = len(dataframe)
    report = {
        column: {
            "count": int(count),
            "percent": round((int(count) / total_rows * 100), 4) if total_rows else 0.0,
        }
        for column, count in missing.items()
    }
    return dataframe, report


def convert_data_types(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, str]], dict[str, int]]:
    changes: dict[str, dict[str, str]] = {}
    invalid_values: dict[str, int] = {}
    if "ts" in dataframe:
        before = str(dataframe["ts"].dtype)
        non_missing = dataframe["ts"].notna()
        numeric_ts = pd.to_numeric(dataframe["ts"], errors="coerce")
        dataframe["ts"] = pd.to_datetime(numeric_ts, unit="s", utc=True, errors="coerce")
        invalid_values["ts"] = int((non_missing & dataframe["ts"].isna()).sum())
        changes["ts"] = {"from": before, "to": str(dataframe["ts"].dtype)}
    for column in NUMERIC_COLUMNS.intersection(dataframe.columns):
        before = str(dataframe[column].dtype)
        non_missing = dataframe[column].notna()
        numeric = pd.to_numeric(dataframe[column], errors="coerce")
        invalid_values[column] = int((non_missing & numeric.isna()).sum())
        if column == "duration":
            dataframe[column] = numeric.astype("Float64")
        else:
            non_null = numeric.dropna()
            is_integral = bool((non_null % 1 == 0).all())
            if is_integral:
                dataframe[column] = numeric.astype("Int64")
            else:
                invalid_values[f"{column}_fractional"] = int(
                    (numeric.notna() & (numeric % 1 != 0)).sum()
                )
                dataframe[column] = numeric.astype("Float64")
        changes[column] = {"from": before, "to": str(dataframe[column].dtype)}
    for column in set(dataframe.columns).difference(NUMERIC_COLUMNS | {"ts"}).difference(IP_COLUMNS):
        if dataframe[column].dtype == "object":
            dataframe[column] = dataframe[column].astype("string")
            changes[column] = {"from": "object", "to": "string"}
    for column in IP_COLUMNS.intersection(dataframe.columns):
        dataframe[column] = dataframe[column].astype("string")
    return dataframe, changes, invalid_values


def save_cleaned_data(dataframe: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(path, index=False, encoding="utf-8")
    return path
