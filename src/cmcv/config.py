"""Configuration management for CMCV."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
ABLATIONS_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "ablations.yaml"


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `overrides` into a deep copy of `base`."""
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(
    config_path: str | Path | None = None,
    ablation_name: str | None = None,
    ablations_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load default CMCV config and optionally apply an ablation or custom overrides."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    if ablation_name and ablation_name != "full_cmcv":
        abl_path = Path(ablations_path) if ablations_path is not None else ABLATIONS_CONFIG_PATH
        with abl_path.open("r", encoding="utf-8") as f:
            abl_data = yaml.safe_load(f) or {}
        ablations = abl_data.get("ablations", {})
        if ablation_name not in ablations:
            available = ", ".join(sorted(ablations.keys()))
            raise ValueError(f"Unknown ablation '{ablation_name}'. Available: {available}")
        abl_overrides = ablations[ablation_name].get("overrides", {})
        cfg = deep_merge(cfg, abl_overrides)

    if overrides:
        cfg = deep_merge(cfg, overrides)

    return cfg
