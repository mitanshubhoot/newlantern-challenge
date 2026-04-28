"""Tests for the dependency-injection seam around the predictor.

The reason engine/cache construction was moved out of import time is so
that handlers can be tested with a fake predictor via FastAPI's
``app.dependency_overrides``. These tests pin that contract.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_predictor


class _FakePredictor:
    """Minimal stand-in that satisfies the same surface as ``CachedPredictor``."""

    def __init__(self, return_value: bool):
        self._return_value = return_value
        self._calls = 0

    def predict(self, current_desc: str, prior_desc: str) -> bool:
        self._calls += 1
        return self._return_value

    @property
    def cache_stats(self) -> dict:
        return {"hits": 0, "misses": self._calls, "maxsize": 1, "currsize": 0}


VALID_PAYLOAD = {
    "cases": [
        {
            "case_id": "C1",
            "current_study": {
                "study_id": "S1",
                "study_description": "CT CHEST",
                "study_date": "2026-01-01",
            },
            "prior_studies": [
                {
                    "study_id": "P1",
                    "study_description": "CT CHEST",
                    "study_date": "2024-01-01",
                },
                {
                    "study_id": "P2",
                    "study_description": "MRI BRAIN",
                    "study_date": "2024-01-01",
                },
            ],
        }
    ]
}


@pytest.fixture
def force_true_client():
    fake = _FakePredictor(return_value=True)
    app.dependency_overrides[get_predictor] = lambda: fake
    try:
        with TestClient(app) as c:
            yield c, fake
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def force_false_client():
    fake = _FakePredictor(return_value=False)
    app.dependency_overrides[get_predictor] = lambda: fake
    try:
        with TestClient(app) as c:
            yield c, fake
    finally:
        app.dependency_overrides.clear()


class TestPredictorDependencyOverride:
    def test_override_forces_all_true(self, force_true_client):
        client, fake = force_true_client
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert all(p["predicted_is_relevant"] is True for p in body["predictions"])
        assert fake._calls == 2

    def test_override_forces_all_false(self, force_false_client):
        client, fake = force_false_client
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert all(p["predicted_is_relevant"] is False for p in body["predictions"])

    def test_override_applies_to_root_handler_too(self, force_true_client):
        client, _ = force_true_client
        response = client.post("/", json=VALID_PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert all(p["predicted_is_relevant"] is True for p in body["predictions"])
