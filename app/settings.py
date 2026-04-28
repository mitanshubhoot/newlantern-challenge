"""
Runtime settings for the Relevant Priors service.

Settings are read once at startup from environment variables and exposed
to request handlers via FastAPI dependency injection (see ``app.main``).
Centralising them here makes it possible to:

* Override the rules config path without code changes (``RULES_CONFIG_PATH``).
* Tune the cache budget per environment (``CACHE_MAX_SIZE``).
* Adjust log verbosity per deployment (``LOG_LEVEL``).

Defaults are conservative and match the values used in the original
import-time bootstrap.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Settings(BaseModel):
    """Service-level configuration knobs.

    All fields have sensible defaults so the service runs unconfigured.
    Use ``Settings.from_env()`` in production; the constructor is open for
    tests that want to inject explicit values.
    """

    rules_config_path: Optional[Path] = Field(
        default=None,
        description="Override path to rules.yaml. None = use packaged default.",
    )
    cache_max_size: int = Field(
        default=10_000,
        ge=1,
        description="Max entries in the prediction LRU cache.",
    )
    log_level: str = Field(
        default="INFO",
        description="Root log level (DEBUG, INFO, WARNING, ERROR).",
    )

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, v: str) -> str:
        upper = v.upper()
        if upper not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"Invalid LOG_LEVEL: {v!r}")
        return upper

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from process environment, with fallback defaults."""
        path_str = os.environ.get("RULES_CONFIG_PATH")
        cache_str = os.environ.get("CACHE_MAX_SIZE", "10000")
        try:
            cache_size = int(cache_str)
        except ValueError as exc:
            raise ValueError(
                f"CACHE_MAX_SIZE must be an integer, got {cache_str!r}"
            ) from exc

        return cls(
            rules_config_path=Path(path_str) if path_str else None,
            cache_max_size=cache_size,
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
        )
