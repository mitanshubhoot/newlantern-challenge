"""Tests for the env-driven Settings object."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.settings import Settings


class TestSettingsDefaults:
    def test_default_construction(self):
        s = Settings()
        assert s.cache_max_size == 10_000
        assert s.log_level == "INFO"
        assert s.rules_config_path is None

    def test_negative_cache_size_rejected(self):
        with pytest.raises(ValueError):
            Settings(cache_max_size=0)

    def test_invalid_log_level_rejected(self):
        with pytest.raises(ValueError):
            Settings(log_level="GIBBERISH")

    def test_log_level_is_normalised_to_upper(self):
        assert Settings(log_level="debug").log_level == "DEBUG"


class TestSettingsFromEnv:
    def test_from_env_uses_defaults_when_unset(self, monkeypatch):
        monkeypatch.delenv("RULES_CONFIG_PATH", raising=False)
        monkeypatch.delenv("CACHE_MAX_SIZE", raising=False)
        monkeypatch.delenv("LOG_LEVEL", raising=False)

        s = Settings.from_env()
        assert s.cache_max_size == 10_000
        assert s.log_level == "INFO"
        assert s.rules_config_path is None

    def test_from_env_reads_overrides(self, monkeypatch):
        monkeypatch.setenv("RULES_CONFIG_PATH", "/tmp/custom-rules.yaml")
        monkeypatch.setenv("CACHE_MAX_SIZE", "256")
        monkeypatch.setenv("LOG_LEVEL", "WARNING")

        s = Settings.from_env()
        assert s.rules_config_path == Path("/tmp/custom-rules.yaml")
        assert s.cache_max_size == 256
        assert s.log_level == "WARNING"

    def test_from_env_rejects_non_integer_cache_size(self, monkeypatch):
        monkeypatch.setenv("CACHE_MAX_SIZE", "huge")
        with pytest.raises(ValueError):
            Settings.from_env()
