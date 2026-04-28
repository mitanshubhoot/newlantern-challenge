"""
FastAPI application for the Relevant Priors classifier.

Endpoints:
    POST /predict  -- main inference endpoint
    POST /         -- mirror of /predict for evaluators that POST to root
    GET  /health   -- version, uptime, and cache stats
    GET  /         -- liveness probe

Every request emits a structured log line with a request id, case count,
prior count, and elapsed milliseconds, which is the surface a deploy
operator would use to debug evaluator timeouts.
"""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI

from app.config import get_config
from app.models import (
    HealthResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
)
from app.rule_engine import RuleEngine, create_cached_predictor

__version__ = "1.0.0"
_start_time = time.time()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("relevant-priors")

app = FastAPI(title="relevant-priors", version=__version__)

_config = get_config()
_engine = RuleEngine(_config)
_predictor = create_cached_predictor(_engine, maxsize=10_000)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check with version, uptime, and cache statistics."""
    return HealthResponse(
        version=__version__,
        uptime_seconds=round(time.time() - _start_time, 2),
        cache_stats=_predictor.cache_stats,
    )


@app.get("/")
def root() -> dict:
    """Liveness probe used by Render/Procfile-style platform health checks."""
    return {"status": "ok", "service": "relevant-priors", "version": __version__}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    """Main prediction endpoint.

    Receives one or more patient cases, each with a current study and a
    list of prior studies, and returns one boolean prediction for every
    prior. The order of predictions matches the order of priors in the
    request, so a downstream caller can zip them deterministically.
    """
    req_id = str(uuid.uuid4())[:8]
    total_priors = sum(len(c.prior_studies) for c in body.cases)
    log.info("req=%s cases=%d priors=%d", req_id, len(body.cases), total_priors)

    t0 = time.perf_counter()
    predictions: list[Prediction] = []

    for case in body.cases:
        cur_desc = case.current_study.study_description
        for prior in case.prior_studies:
            predictions.append(
                Prediction(
                    case_id=case.case_id,
                    study_id=prior.study_id,
                    predicted_is_relevant=_predictor.predict(
                        cur_desc, prior.study_description
                    ),
                )
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    log.info(
        "req=%s predictions=%d elapsed=%.1fms cache=%s",
        req_id,
        len(predictions),
        elapsed_ms,
        _predictor.cache_stats,
    )

    return PredictResponse(predictions=predictions)


@app.post("/", response_model=PredictResponse)
def predict_root(body: PredictRequest) -> PredictResponse:
    """Mirror of ``/predict`` for evaluators that POST to the root."""
    return predict(body)
