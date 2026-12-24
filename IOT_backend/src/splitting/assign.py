"""Assign campaign segments to leakage-safe train/validation/test tiers.

Attack campaigns are the leakage unit: each attack segment is wholly assigned to
one tier. Because most attack types only appear in two capture files, the
earliest segment of every type goes to train and the latest to test, while
validation is carved from the time tail of each train campaign. ``normal`` rows
are background traffic and are time-partitioned within each file so that benign
examples exist in every tier.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_VAL_FRACTION = 0.15
DEFAULT_EMBARGO = "10 minutes"
TRAIN_NORMAL_FRACTION = 0.70
VAL_NORMAL_FRACTION = 0.85


def load_manifest(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text(encoding="utf-8"))


def assign_segments(
    manifest: dict[str, Any], *, val_fraction: float = DEFAULT_VAL_FRACTION
) -> list[dict[str, Any]]:
    """Return the manifest segments annotated with ``tier`` and ``val_fraction``."""
    segments = manifest["segments"]
    attack_by_type: dict[str, list[dict[str, Any]]] = {}
    for segment in segments:
        if segment["label"] == 1:
            attack_by_type.setdefault(segment["type"], []).append(segment)

    assignments: dict[str, dict[str, Any]] = {}
    for type_name, type_segments in sorted(attack_by_type.items()):
        ordered = sorted(type_segments, key=lambda segment: segment["t_start"])
        for index, segment in enumerate(ordered):
            if len(ordered) == 1:
                tier, reason = "test", "single-segment type: test-only"
            elif index == 0:
                tier, reason = "train", "earliest segment for type"
            elif index == len(ordered) - 1:
                tier, reason = "test", "latest segment for type"
            else:
                tier, reason = "val", "intermediate segment for type"
            assignments[segment["segment_id"]] = {
                "tier": tier,
                "val_fraction": val_fraction if tier == "train" else 0.0,
                "reason": reason,
            }

    for segment in segments:
        if segment["label"] == 0:
            assignments[segment["segment_id"]] = {
                "tier": "normal_time",
                "val_fraction": 0.0,
                "reason": "normal background: time split per file",
            }

    return [{**segment, **assignments[segment["segment_id"]]} for segment in segments]
