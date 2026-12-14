"""Reusable, memory-conscious data preparation utilities for GraphShield."""

__all__ = ["run_cleaning_pipeline"]


def run_cleaning_pipeline(*args: object, **kwargs: object) -> object:
    """Load the pipeline lazily so ``python -m preprocessing.pipeline`` is quiet."""
    from .pipeline import run_cleaning_pipeline as _run_cleaning_pipeline

    return _run_cleaning_pipeline(*args, **kwargs)
