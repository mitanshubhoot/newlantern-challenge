"""Tests for the local scorer's denominator-integrity guarantees.

The point: any prior in ``data["cases"]`` that doesn't have a truth row
must be treated as a hard error by default. Silently skipping it would
inflate accuracy denominators and make changes look more or less
effective than they really are.
"""

from __future__ import annotations

import pytest

from scorer import (
    _audit_truth_coverage,
    build_truth_lookup,
    run_full_eval,
    run_grouped_cv,
    run_robustness,
)


def _data_with(case_priors: list[tuple[str, list[str]]]) -> dict:
    """Build a tiny ``data`` dict for tests."""
    return {
        "cases": [
            {
                "case_id": case_id,
                "patient_id": case_id,
                "current_study": {
                    "study_id": f"{case_id}-cur",
                    "study_description": "CT CHEST",
                    "study_date": "2026-01-01",
                },
                "prior_studies": [
                    {
                        "study_id": pid,
                        "study_description": "CT CHEST",
                        "study_date": "2024-01-01",
                    }
                    for pid in priors
                ],
            }
            for case_id, priors in case_priors
        ],
        "truth": [],  # populated separately by the test
    }


class TestTruthCoverageAudit:
    def test_no_missing_returns_empty(self):
        data = _data_with([("c1", ["p1", "p2"])])
        truth = {("c1", "p1"): True, ("c1", "p2"): False}
        assert _audit_truth_coverage(data, truth) == []

    def test_missing_returns_pairs(self):
        data = _data_with([("c1", ["p1", "p2"])])
        truth = {("c1", "p1"): True}  # p2 missing
        assert _audit_truth_coverage(data, truth) == [("c1", "p2")]


class TestStrictModeFailsLoudly:
    def test_run_full_eval_strict_raises_on_missing(self, engine):
        data = _data_with([("c1", ["p1", "p2"])])
        truth = {("c1", "p1"): True}
        with pytest.raises(ValueError, match="missing labels"):
            run_full_eval(engine, data, truth)

    def test_run_full_eval_non_strict_skips(self, engine):
        data = _data_with([("c1", ["p1", "p2"])])
        truth = {("c1", "p1"): True}
        result = run_full_eval(engine, data, truth, strict=False)
        # Only the labeled prior contributes to the denominator.
        assert result["total"] == 1
        assert result["skipped_no_truth"] == 1
        assert result["missing_truth_count"] == 1

    def test_run_grouped_cv_strict_raises(self, config):
        data = _data_with([("c1", ["p1", "p2"])])
        truth = {("c1", "p1"): True}
        with pytest.raises(ValueError, match="missing labels"):
            run_grouped_cv(config, data, truth, n_folds=2)

    def test_run_robustness_strict_raises(self, config):
        data = _data_with([("c1", ["p1", "p2"])])
        truth = {("c1", "p1"): True}
        with pytest.raises(ValueError, match="missing labels"):
            run_robustness(config, data, truth, n_perturbations=1)


class TestBuildTruthLookup:
    def test_round_trip(self):
        truth_rows = [
            {"case_id": "c1", "study_id": "p1", "is_relevant_to_current": True},
            {"case_id": "c1", "study_id": "p2", "is_relevant_to_current": False},
        ]
        lookup = build_truth_lookup({"truth": truth_rows})
        assert lookup[("c1", "p1")] is True
        assert lookup[("c1", "p2")] is False
