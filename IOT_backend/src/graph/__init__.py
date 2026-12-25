"""Graph construction utilities for GraphShield."""

from __future__ import annotations

from typing import Any

__all__ = [
    "aggregate_edges",
    "assign_windows",
    "build_edge_table",
    "build_node_table",
    "build_nodes",
    "build_pipeline",
    "build_window_graph",
    "encode_edges",
    "encode_nodes",
    "encode_split",
    "encoder_checks",
    "export_split_graphs",
    "fit_encoder",
    "graph_checks",
    "load_encoder",
    "safe_graph_filename",
    "save_encoder",
    "summarize_windows",
    "validate_windows",
]


def aggregate_edges(*args: object, **kwargs: object) -> Any:
    """Load the edge aggregator lazily to keep module imports cheap."""
    from .edges import aggregate_edges as _aggregate_edges

    return _aggregate_edges(*args, **kwargs)


def assign_windows(*args: object, **kwargs: object) -> Any:
    """Load the window assigner lazily to keep module imports cheap."""
    from .windows import assign_windows as _assign_windows

    return _assign_windows(*args, **kwargs)


def build_edge_table(*args: object, **kwargs: object) -> Any:
    """Load the edge table builder lazily to keep module imports cheap."""
    from .edges import build_edge_table as _build_edge_table

    return _build_edge_table(*args, **kwargs)


def build_node_table(*args: object, **kwargs: object) -> Any:
    """Load the node table builder lazily to keep module imports cheap."""
    from .nodes import build_node_table as _build_node_table

    return _build_node_table(*args, **kwargs)


def build_nodes(*args: object, **kwargs: object) -> Any:
    """Load the node builder lazily to keep module imports cheap."""
    from .nodes import build_nodes as _build_nodes

    return _build_nodes(*args, **kwargs)


def build_pipeline(*args: object, **kwargs: object) -> Any:
    """Load the pipeline builder lazily to keep module imports cheap."""
    from .builder import build_pipeline as _build_pipeline

    return _build_pipeline(*args, **kwargs)


def build_window_graph(*args: object, **kwargs: object) -> Any:
    """Load the PyG window builder lazily to keep module imports cheap."""
    from .pyg_export import build_window_graph as _build_window_graph

    return _build_window_graph(*args, **kwargs)


def encode_edges(*args: object, **kwargs: object) -> Any:
    """Load the edge encoder lazily to keep module imports cheap."""
    from .features import encode_edges as _encode_edges

    return _encode_edges(*args, **kwargs)


def encode_nodes(*args: object, **kwargs: object) -> Any:
    """Load the node encoder lazily to keep module imports cheap."""
    from .features import encode_nodes as _encode_nodes

    return _encode_nodes(*args, **kwargs)


def encode_split(*args: object, **kwargs: object) -> Any:
    """Load the split encoder lazily to keep module imports cheap."""
    from .features import encode_split as _encode_split

    return _encode_split(*args, **kwargs)


def encoder_checks(*args: object, **kwargs: object) -> Any:
    """Load the encoder validator lazily to keep module imports cheap."""
    from .features import encoder_checks as _encoder_checks

    return _encoder_checks(*args, **kwargs)


def export_split_graphs(*args: object, **kwargs: object) -> Any:
    """Load the PyG split exporter lazily to keep module imports cheap."""
    from .pyg_export import export_split_graphs as _export_split_graphs

    return _export_split_graphs(*args, **kwargs)


def fit_encoder(*args: object, **kwargs: object) -> Any:
    """Load the encoder fitter lazily to keep module imports cheap."""
    from .features import fit_encoder as _fit_encoder

    return _fit_encoder(*args, **kwargs)


def graph_checks(*args: object, **kwargs: object) -> Any:
    """Load the graph validator lazily to keep module imports cheap."""
    from .pyg_export import graph_checks as _graph_checks

    return _graph_checks(*args, **kwargs)


def load_encoder(*args: object, **kwargs: object) -> Any:
    """Load the encoder loader lazily to keep module imports cheap."""
    from .features import load_encoder as _load_encoder

    return _load_encoder(*args, **kwargs)


def safe_graph_filename(*args: object, **kwargs: object) -> Any:
    """Load the safe filename helper lazily to keep module imports cheap."""
    from .pyg_export import safe_graph_filename as _safe_graph_filename

    return _safe_graph_filename(*args, **kwargs)


def save_encoder(*args: object, **kwargs: object) -> Any:
    """Load the encoder writer lazily to keep module imports cheap."""
    from .features import save_encoder as _save_encoder

    return _save_encoder(*args, **kwargs)


def summarize_windows(*args: object, **kwargs: object) -> Any:
    """Load the window summarizer lazily to keep module imports cheap."""
    from .windows import summarize_windows as _summarize_windows

    return _summarize_windows(*args, **kwargs)


def validate_windows(*args: object, **kwargs: object) -> Any:
    """Load the window validator lazily to keep module imports cheap."""
    from .windows import validate_windows as _validate_windows

    return _validate_windows(*args, **kwargs)
