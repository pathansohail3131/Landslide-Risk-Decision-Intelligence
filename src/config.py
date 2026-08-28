"""Central config loader. Every path used anywhere in src/ or scripts/
must come through here — never hardcode an absolute path in a module.
"""
from __future__ import annotations

import functools
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@functools.lru_cache(maxsize=1)
def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative_path: str) -> Path:
    """Resolve a path from config.yaml (always given relative to project root)."""
    return PROJECT_ROOT / relative_path


def get_path(*keys: str) -> Path:
    """Walk config['paths'] (or a nested dict) by key path and resolve it.

    Example: get_path("factor_rasters", "elevation")
             get_path("split_csv")
    """
    cfg = load_config()["paths"]
    node = cfg
    for k in keys:
        node = node[k]
    if not isinstance(node, str):
        raise KeyError(f"Path lookup {keys} did not resolve to a string: {node!r}")
    return resolve_path(node)
