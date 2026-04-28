"""Tests for the bounded LRU cache wrapper."""

import pytest

from app.rule_engine import create_cached_predictor


class TestCacheBehavior:
    def test_identical_inputs_cached(self, engine):
        predictor = create_cached_predictor(engine, maxsize=100)

        r1 = predictor.predict("CT CHEST WITH CNTRST", "CT CHEST WITHOUT CNTRST")
        stats1 = predictor.cache_stats
        assert stats1["misses"] == 1
        assert stats1["hits"] == 0

        r2 = predictor.predict("CT CHEST WITH CNTRST", "CT CHEST WITHOUT CNTRST")
        stats2 = predictor.cache_stats
        assert stats2["hits"] == 1
        assert stats2["misses"] == 1

        assert r1 == r2

    def test_whitespace_and_case_variants_share_cache_entry(self, engine):
        # Cache key is the normalized description, so trivial whitespace or
        # casing differences must collapse to a single cache entry. This is
        # a deliberate design choice (the engine already normalizes), and
        # the test pins it.
        predictor = create_cached_predictor(engine, maxsize=100)
        predictor.predict("CT CHEST WITH CNTRST", "CT CHEST WITHOUT CNTRST")
        predictor.predict("  ct chest with cntrst  ", "ct chest without cntrst")

        stats = predictor.cache_stats
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["currsize"] == 1

    def test_different_inputs_no_collision(self, engine):
        predictor = create_cached_predictor(engine, maxsize=100)

        predictor.predict("CT CHEST WITH CNTRST", "CT CHEST WITHOUT CNTRST")
        predictor.predict("MRI BRAIN WITHOUT CONTRAST", "DXA (Hip/Spine Only)")

        stats = predictor.cache_stats
        assert stats["misses"] == 2
        assert stats["hits"] == 0
        assert stats["currsize"] == 2

    def test_cache_bounded_by_maxsize(self, engine):
        small_cache = create_cached_predictor(engine, maxsize=5)
        descriptions = [
            "CT CHEST WITH CNTRST",
            "MRI BRAIN WITHOUT CONTRAST",
            "XR Chest 1V Frontal Only",
            "US ABDOMINAL",
            "MAMMOGRAPHY SCREENING BILATERAL",
            "DXA (Hip/Spine Only)",
            "CT HEAD WITHOUT CNTRST",
            "MRI lumbar spine wo con",
        ]

        for desc in descriptions:
            small_cache.predict(desc, "CT CHEST")

        stats = small_cache.cache_stats
        assert stats["currsize"] <= 5
        assert stats["maxsize"] == 5

    def test_cache_clear(self, engine):
        predictor = create_cached_predictor(engine, maxsize=100)
        predictor.predict("CT CHEST WITH CNTRST", "CT CHEST WITHOUT CNTRST")
        assert predictor.cache_stats["currsize"] == 1

        predictor.clear_cache()
        assert predictor.cache_stats["currsize"] == 0

    def test_cache_stats_structure(self, engine):
        predictor = create_cached_predictor(engine, maxsize=100)
        stats = predictor.cache_stats
        assert {"hits", "misses", "maxsize", "currsize"} <= set(stats)
