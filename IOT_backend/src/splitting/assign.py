"""Assign window-level attack campaigns to leakage-safe split tiers.

Time is split at the level of complete windows: every ``(source_file, UTC hour)``
window is assigned wholly to one split and is never divided row by row. Attack
campaigns are the leakage unit: segments of the same attack type are merged into
one campaign when they overlap or touch across capture files (for example a
continuous injection wave captured in files 11 and 12), and each campaign is
assigned wholly to one tier. Normal-only windows are time-partitioned per file.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .segments import gap_to_seconds

DEFAULT_VAL_FRACTION = 0.15
DEFAULT_BRIDGE_GAP = "10 minutes"
TRAIN_NORMAL_FRACTION = 0.70
VAL_NORMAL_FRACTION = 0.85


def load_manifest(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text(encoding="utf-8"))


def _parse_ts(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        raise ValueError(f"Segment timestamps must be timezone-aware, got {value!r}")
    return parsed


def merge_campaigns(
    segments: list[dict[str, Any]],
    *,
    bridge_gap: str = DEFAULT_BRIDGE_GAP,
) -> list[dict[str, Any]]:
    """Merge attack segments into campaigns, bridging continuous cross-file attacks."""
    bridge_seconds = gap_to_seconds(bridge_gap)
    attack_by_type: dict[str, list[dict[str, Any]]] = {}
    for segment in segments:
        if int(segment["label"]) == 1:
            attack_by_type.setdefault(segment["type"], []).append(segment)

    campaigns: list[dict[str, Any]] = []
    for type_name, type_segments in sorted(attack_by_type.items()):
        ordered = sorted(
            type_segments,
            key=lambda item: (
                _parse_ts(item["t_start"]),
                _parse_ts(item["t_end"]),
                str(item["source_file"]),
                str(item["segment_id"]),
            ),
        )
        groups: list[dict[str, Any]] = []
        for segment in ordered:
            start = _parse_ts(segment["t_start"])
            end = _parse_ts(segment["t_end"])
            if groups:
                current = groups[-1]
                gap_seconds = (start - current["t_end"]).total_seconds()
                if gap_seconds <= bridge_seconds:
                    current["t_end"] = max(current["t_end"], end)
                    current["source_files"].add(str(segment["source_file"]))
                    current["segment_ids"].append(str(segment["segment_id"]))
                    continue
            groups.append(
                {
                    "type": type_name,
                    "t_start": start,
                    "t_end": end,
                    "source_files": {str(segment["source_file"])},
                    "segment_ids": [str(segment["segment_id"])],
                }
            )
        for index, group in enumerate(groups, start=1):
            campaigns.append(
                {
                    "campaign_id": f"{type_name}:{index}",
                    "type": type_name,
                    "label": 1,
                    "t_start": group["t_start"].isoformat(),
                    "t_end": group["t_end"].isoformat(),
                    "source_files": sorted(group["source_files"]),
                    "segment_ids": group["segment_ids"],
                    "n_segments": len(group["segment_ids"]),
                    "is_cross_file": len(group["source_files"]) > 1,
                }
            )
    campaigns.sort(key=lambda item: (_parse_ts(item["t_start"]), item["type"]))
    return campaigns


def assign_campaigns(
    campaigns: list[dict[str, Any]],
    *,
    val_fraction: float = DEFAULT_VAL_FRACTION,
) -> list[dict[str, Any]]:
    """Assign campaign tiers: earliest train, latest test, intermediates val.

    A type with a single continuous campaign is kept whole in test so every
    attack type is represented there. Train campaigns carry ``val_fraction`` so
    the split writer can carve their tail windows into validation.
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction!r}")
    by_type: dict[str, list[dict[str, Any]]] = {}
    for campaign in campaigns:
        by_type.setdefault(campaign["type"], []).append(campaign)

    assigned: list[dict[str, Any]] = []
    for type_name, items in sorted(by_type.items()):
        ordered = sorted(items, key=lambda item: _parse_ts(item["t_start"]))
        for index, campaign in enumerate(ordered):
            if len(ordered) == 1:
                tier = "test"
                reason = "single continuous campaign: test-only"
            elif index == 0:
                tier = "train"
                reason = "earliest campaign for type"
            elif index == len(ordered) - 1:
                tier = "test"
                reason = "latest campaign for type"
            else:
                tier = "val"
                reason = "intermediate campaign for type"
            assigned.append(
                {
                    **campaign,
                    "tier": tier,
                    "val_fraction": val_fraction if tier == "train" else 0.0,
                    "reason": reason,
                }
            )
    assigned.sort(key=lambda item: (_parse_ts(item["t_start"]), item["type"]))
    return assigned
