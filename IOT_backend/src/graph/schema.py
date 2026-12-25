"""Graph schema constants and IP classification helpers for GraphShield."""

from __future__ import annotations

import ipaddress

SPLITS = ("train", "val", "test")

DEFAULT_WINDOW = "1h"
WINDOW_START_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
WINDOW_START_COLUMN = "window_start"
WINDOW_KEY_COLUMN = "window_key"
SOURCE_FILE_COLUMN = "source_file"

FLOW_LABEL_COLUMN = "label"
FLOW_TYPE_COLUMN = "type"
NODE_LABEL_COLUMN = "y"

INTERNAL_NETWORK = ipaddress.ip_network("192.168.1.0/24")

EXCLUDED_IPS = frozenset(
    {
        "0.0.0.0",
        "127.0.0.1",
        "192.168.1.255",
        "255.255.255.255",
    }
)

EXCLUDED_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
)

EDGE_NUMERIC_FEATURES = (
    "flow_count",
    "src_bytes_sum",
    "src_bytes_mean",
    "dst_bytes_sum",
    "dst_bytes_mean",
    "src_pkts_sum",
    "src_pkts_mean",
    "dst_pkts_sum",
    "dst_pkts_mean",
    "missed_bytes_sum",
    "duration_mean",
    "duration_max",
)

EDGE_CATEGORICAL_FEATURES = (
    "proto",
    "conn_state",
    "service",
)

EDGE_FEATURE_COLUMNS = EDGE_NUMERIC_FEATURES + EDGE_CATEGORICAL_FEATURES

EDGE_TARGET_COLUMNS = ("edge_label", "edge_attack_type", "attack_flow_count")

# Node labelling rule (y=1 means Suspicious). TON_IoT also marks a victim's
# replies as attack flows, so "sent at least one attack flow" would flag victims.
DOCUMENTED_ATTACKERS = frozenset(f"192.168.1.{host}" for host in range(30, 40))
LABEL_MIN_ATTACK_FLOWS = 10
LABEL_MIN_ATTACK_SHARE = 0.5

NODE_NUMERIC_FEATURES = (
    "in_degree",
    "out_degree",
    "unique_peers",
    "flow_count",
    "src_bytes_total",
    "dst_bytes_total",
    "src_pkts_total",
    "dst_pkts_total",
    "mean_duration",
)

NODE_BINARY_FEATURES = ("is_internal",)

NODE_FEATURES = NODE_NUMERIC_FEATURES + NODE_BINARY_FEATURES

FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {
        "label",
        "type",
        "y",
        "edge_label",
        "edge_attack_type",
        "attack_flow_count",
        "failed_connection_ratio",
    }
)

SERVICE_MISSING_TOKEN = "missing"
CATEGORICAL_UNKNOWN_TOKEN = "other"

__all__ = [
    "CATEGORICAL_UNKNOWN_TOKEN",
    "DEFAULT_WINDOW",
    "DOCUMENTED_ATTACKERS",
    "EDGE_CATEGORICAL_FEATURES",
    "EDGE_FEATURE_COLUMNS",
    "EDGE_NUMERIC_FEATURES",
    "EDGE_TARGET_COLUMNS",
    "EXCLUDED_IPS",
    "EXCLUDED_NETWORKS",
    "FLOW_LABEL_COLUMN",
    "FLOW_TYPE_COLUMN",
    "FORBIDDEN_FEATURE_COLUMNS",
    "INTERNAL_NETWORK",
    "LABEL_MIN_ATTACK_FLOWS",
    "LABEL_MIN_ATTACK_SHARE",
    "NODE_BINARY_FEATURES",
    "NODE_FEATURES",
    "NODE_LABEL_COLUMN",
    "NODE_NUMERIC_FEATURES",
    "SERVICE_MISSING_TOKEN",
    "SOURCE_FILE_COLUMN",
    "SPLITS",
    "WINDOW_KEY_COLUMN",
    "WINDOW_START_COLUMN",
    "WINDOW_START_FORMAT",
    "is_excluded_ip",
    "is_internal_ip",
]


def _parse_ip(value: str) -> ipaddress.IPv4Address | None:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return None
    return address if isinstance(address, ipaddress.IPv4Address) else None


def is_excluded_ip(value: str) -> bool:
    """Return True for invalid, non-IPv4, loopback, broadcast, or reserved IPs."""
    address = _parse_ip(value)
    if address is None:
        return True
    if str(address) in EXCLUDED_IPS:
        return True
    return any(address in network for network in EXCLUDED_NETWORKS)


def is_internal_ip(value: str) -> bool:
    """Return True when the IP is a monitored LAN address and not excluded."""
    if is_excluded_ip(value):
        return False
    address = _parse_ip(value)
    assert address is not None
    return address in INTERNAL_NETWORK
