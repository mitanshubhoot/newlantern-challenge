"""End-to-end tests for the FastAPI contract.

These tests verify the wire contract: every prior gets one prediction,
``predicted_is_relevant`` is a JSON boolean, malformed input returns 422,
and the health endpoint exposes the fields a deploy operator needs to
debug.
"""

import time

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    # ``with TestClient(app)`` is required so that FastAPI's lifespan
    # (which builds the engine, cache, and settings) actually runs. A
    # bare ``TestClient(app)`` skips lifespan and would leave
    # ``app.state.predictor`` unset.
    with TestClient(app) as c:
        yield c


VALID_PAYLOAD = {
    "challenge_id": "relevant-priors-v1",
    "schema_version": 1,
    "generated_at": "2026-04-16T12:00:00.000Z",
    "cases": [
        {
            "case_id": "1001016",
            "patient_id": "606707",
            "patient_name": "Andrews, Micheal",
            "current_study": {
                "study_id": "3100042",
                "study_description": "MRI BRAIN STROKE LIMITED WITHOUT CONTRAST",
                "study_date": "2026-03-08",
            },
            "prior_studies": [
                {
                    "study_id": "2453245",
                    "study_description": "MRI BRAIN STROKE LIMITED WITHOUT CONTRAST",
                    "study_date": "2020-03-08",
                },
                {
                    "study_id": "992654",
                    "study_description": "CT HEAD WITHOUT CNTRST",
                    "study_date": "2021-03-08",
                },
            ],
        }
    ],
}


class TestPredictEndpoint:
    def test_predict_returns_200(self, client):
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200

    def test_predict_correct_schema(self, client):
        response = client.post("/predict", json=VALID_PAYLOAD)
        body = response.json()
        assert "predictions" in body
        assert isinstance(body["predictions"], list)
        for pred in body["predictions"]:
            assert {"case_id", "study_id", "predicted_is_relevant"} <= set(pred)

    def test_every_prior_gets_prediction(self, client):
        response = client.post("/predict", json=VALID_PAYLOAD)
        body = response.json()
        predictions = body["predictions"]

        expected_priors = []
        for case in VALID_PAYLOAD["cases"]:
            for prior in case["prior_studies"]:
                expected_priors.append((case["case_id"], prior["study_id"]))

        actual = [(p["case_id"], p["study_id"]) for p in predictions]
        assert len(actual) == len(expected_priors)
        assert set(actual) == set(expected_priors)

    def test_predicted_is_relevant_is_boolean(self, client):
        response = client.post("/predict", json=VALID_PAYLOAD)
        body = response.json()
        for pred in body["predictions"]:
            assert isinstance(pred["predicted_is_relevant"], bool), (
                f"predicted_is_relevant is {type(pred['predicted_is_relevant'])}, "
                f"not bool: {pred['predicted_is_relevant']!r}"
            )

    def test_response_time_under_5s(self, client):
        # Smoke-only: a single-case payload returns well under a second
        # locally, so this is a regression tripwire, not a production SLA.
        start = time.perf_counter()
        response = client.post("/predict", json=VALID_PAYLOAD)
        elapsed = time.perf_counter() - start
        assert response.status_code == 200
        assert elapsed < 5.0, f"Response took {elapsed:.2f}s, exceeding 5s limit"

    def test_malformed_input_returns_422(self, client):
        bad_payload = {"cases": [{"case_id": "bad"}]}
        response = client.post("/predict", json=bad_payload)
        assert response.status_code == 422

    def test_post_root_malformed_input_returns_422(self, client):
        # Root mirror must validate identically to /predict.
        response = client.post("/", json={"cases": [{"case_id": "bad"}]})
        assert response.status_code == 422

    def test_empty_cases_returns_empty_predictions(self, client):
        payload = {"challenge_id": "relevant-priors-v1", "schema_version": 1, "cases": []}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert response.json()["predictions"] == []

    def test_post_root_mirrors_predict(self, client):
        response = client.post("/", json=VALID_PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert "predictions" in body
        assert len(body["predictions"]) == 2

    def test_unknown_top_level_fields_are_ignored(self, client):
        # Forward-compatibility: extra top-level fields the evaluator might
        # add should not break the endpoint.
        payload = dict(VALID_PAYLOAD)
        payload["future_field"] = {"foo": 1}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_invalid_study_date_returns_422(self, client):
        # study_date is typed as datetime.date — Pydantic must reject a
        # non-ISO string with 422 rather than letting it through silently.
        bad = {
            "cases": [
                {
                    "case_id": "1",
                    "current_study": {
                        "study_id": "1",
                        "study_description": "CT CHEST",
                        "study_date": "not-a-date",
                    },
                    "prior_studies": [],
                }
            ]
        }
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_invalid_generated_at_returns_422(self, client):
        # generated_at is typed as datetime — bogus values must 422.
        bad = dict(VALID_PAYLOAD)
        bad["generated_at"] = "yesterday"
        response = client.post("/predict", json=bad)
        assert response.status_code == 422


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_version(self, client):
        body = client.get("/health").json()
        assert "version" in body and isinstance(body["version"], str)

    def test_health_has_uptime(self, client):
        body = client.get("/health").json()
        assert "uptime_seconds" in body
        assert isinstance(body["uptime_seconds"], (int, float))
        assert body["uptime_seconds"] >= 0

    def test_health_has_cache_stats(self, client):
        body = client.get("/health").json()
        stats = body["cache_stats"]
        assert {"hits", "misses", "maxsize", "currsize"} <= set(stats)

    def test_root_get_returns_ok(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
