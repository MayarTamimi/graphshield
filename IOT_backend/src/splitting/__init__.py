"""Leakage-safe splitting utilities for GraphShield."""

from __future__ import annotations

from typing import Any

__all__ = ["assign_segments", "build_segments", "run_split"]


def build_segments(*args: object, **kwargs: object) -> Any:
    """Load the segment builder lazily so ``python -m splitting.segments`` is quiet."""
    from .segments import build_segments as _build_segments

    return _build_segments(*args, **kwargs)


def assign_segments(*args: object, **kwargs: object) -> Any:
    """Load the segment assigner lazily to keep module imports cheap."""
    from .assign import assign_segments as _assign_segments

    return _assign_segments(*args, **kwargs)


def run_split(*args: object, **kwargs: object) -> Any:
    """Load the split writer lazily to keep module imports cheap."""
    from .split import run_split as _run_split

    return _run_split(*args, **kwargs)
