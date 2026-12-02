"""Path helpers for flat Nav channels and condition-organized Nav1.1."""

from pathlib import Path

NAV1_1_CONDITION = "efield_both"


def channel_root(src_root: Path, channel: str) -> Path:
    """Return a channel's data root, defaulting Nav1.1 to the E-field condition."""
    root = src_root / channel
    return root / NAV1_1_CONDITION if channel == "nav1-1" else root

def results_root(results_base: Path, channel: str) -> Path:
    """Return a channel's result root, preserving the flat layout elsewhere."""
    root = results_base / channel
    return root / NAV1_1_CONDITION if channel == "nav1-1" else root
