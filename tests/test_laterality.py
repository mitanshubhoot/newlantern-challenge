"""Tests for laterality extraction and the engine's laterality-conflict
gate. Conflicts only block on shared/adjacent unilateral regions; they are
ignored when at least one side is bilateral or unspecified."""

import pytest

from app.description_parser import extract_laterality


class TestLateralityExtraction:
    def test_right_explicit(self, config):
        assert extract_laterality("KNEE, RIGHT - 2 VIEWS", config["laterality_patterns"]) == "right"

    def test_left_explicit(self, config):
        assert extract_laterality("ANKLE, LEFT - COMPLETE MIN 3 VIEWS", config["laterality_patterns"]) == "left"

    def test_bilateral_explicit(self, config):
        assert extract_laterality("MAMMOGRAPHY SCREENING BILATERAL", config["laterality_patterns"]) == "bilateral"

    def test_bilateral_bi(self, config):
        assert extract_laterality("MAM screen BI with tomo", config["laterality_patterns"]) == "bilateral"

    def test_none(self, config):
        assert extract_laterality("CT CHEST WITHOUT CNTRST", config["laterality_patterns"]) == "none"

    def test_rt_abbreviation(self, config):
        assert extract_laterality("MAM diagnostic RT with tomo", config["laterality_patterns"]) == "right"

    def test_lt_abbreviation(self, config):
        assert extract_laterality("MAM diagnostic LT with tomo", config["laterality_patterns"]) == "left"

    def test_simultaneous_left_and_right_is_bilateral(self, config):
        assert extract_laterality(
            "VAS VENOUS DOPPLER LE BIL RT LT", config["laterality_patterns"]
        ) == "bilateral"


class TestLateralityConflicts:
    def test_left_vs_right_not_relevant(self, engine):
        assert engine.predict(
            "KNEE, LEFT - 1 OR 2 VIEWS", "KNEE, RIGHT - 1 OR 2 VIEWS"
        ) is False

    def test_right_vs_left_not_relevant(self, engine):
        assert engine.predict(
            "ANKLE, RIGHT - COMPLETE MIN 3 VIEWS",
            "ANKLE, LEFT - COMPLETE MIN 3 VIEWS",
        ) is False

    def test_bilateral_vs_left_relevant(self, engine):
        assert engine.predict(
            "MAMMOGRAPHY SCREENING BILATERAL", "MAM diagnostic LT with tomo"
        ) is True

    def test_bilateral_vs_right_relevant(self, engine):
        assert engine.predict(
            "MAMMOGRAPHY SCREENING BILATERAL", "MAM diagnostic RT with tomo"
        ) is True

    def test_bilateral_vs_bilateral_relevant(self, engine):
        assert engine.predict(
            "MAMMOGRAPHY SCREENING BILATERAL", "MAMMOGRAPHY SCREENING BILATERAL"
        ) is True

    def test_same_side_relevant(self, engine):
        assert engine.predict(
            "KNEE, LEFT - 1 OR 2 VIEWS", "KNEE, LEFT - 1 OR 2 VIEWS"
        ) is True

    def test_unspecified_no_conflict(self, engine):
        assert engine.predict(
            "MRI BRAIN WITHOUT CONTRAST", "MRI BRAIN WITHOUT CONTRAST"
        ) is True

    def test_both_unspecified_no_conflict(self, engine):
        assert engine.predict(
            "CT CHEST WITHOUT CNTRST", "CT CHEST WITHOUT CNTRST"
        ) is True

    def test_laterality_only_blocks_unilateral_regions(self, engine):
        # Chest is bilateral by anatomy; a laterality token on a chest study
        # should never block a chest-vs-chest match.
        assert engine.predict(
            "CT CHEST RIGHT W CON", "CT CHEST LEFT WO CON"
        ) is True
