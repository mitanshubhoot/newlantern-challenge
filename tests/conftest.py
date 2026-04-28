"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import load_config
from app.rule_engine import CachedPredictor, RuleEngine, create_cached_predictor


@pytest.fixture(scope="session")
def config() -> dict:
    """Load rules.yaml once per test session."""
    config_path = Path(__file__).parent.parent / "config" / "rules.yaml"
    return load_config(config_path)


@pytest.fixture(scope="session")
def engine(config) -> RuleEngine:
    """Engine is stateless, so a session-scoped instance is safe to share."""
    return RuleEngine(config)


@pytest.fixture
def predictor(engine) -> CachedPredictor:
    """Per-test predictor with a fresh, empty cache."""
    return create_cached_predictor(engine, maxsize=100)
