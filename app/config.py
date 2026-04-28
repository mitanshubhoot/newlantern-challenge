"""
Config loader for ``rules.yaml``.

Loads, validates, and caches the classification config. Validation runs at
load time so any structural error fails fast at startup rather than at the
first inference call.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = (
    "thresholds",
    "modality_rules",
    "modality_compatibility",
    "body_regions",
    "adjacent_regions",
    "wholebody_relevant_regions",
    "bone_scan_relevant_regions",
    "unilateral_regions",
    "laterality_patterns",
)

REQUIRED_THRESHOLDS = ("relevant", "direct_overlap_score", "adjacent_score")


def _find_config_path() -> Path:
    """Locate ``rules.yaml`` from an explicit env var or the package layout."""
    if env_path := os.environ.get("RULES_CONFIG_PATH"):
        return Path(env_path)
    return Path(__file__).parent.parent / "config" / "rules.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the rules config.

    Raises:
        FileNotFoundError: if the config file is missing.
        ValueError: if a required section is missing or the modality
            compatibility matrix is asymmetric.
    """
    config_path = path or _find_config_path()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    _validate_config(config)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    for section in REQUIRED_SECTIONS:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")

    thresholds = config["thresholds"]
    for key in REQUIRED_THRESHOLDS:
        if key not in thresholds:
            raise ValueError(f"Missing threshold: {key}")

    # Modality compatibility must be symmetric, except UNKNOWN which acts as
    # a wildcard and is not required to appear on the right-hand side of
    # every other modality.
    compat = config["modality_compatibility"]
    for mod_a, compatible_list in compat.items():
        if mod_a == "UNKNOWN":
            continue
        for mod_b in compatible_list:
            if mod_b == "UNKNOWN":
                continue
            if mod_b not in compat:
                continue
            if mod_a not in compat.get(mod_b, []):
                raise ValueError(
                    f"Modality compatibility not symmetric: {mod_a} lists "
                    f"{mod_b} but {mod_b} does not list {mod_a}"
                )


_config: dict[str, Any] | None = None


def get_config() -> dict[str, Any]:
    """Return the loaded config, loading it on first access."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
