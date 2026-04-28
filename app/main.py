"""
FastAPI application for the Relevant Priors classifier.

Endpoints:
    POST /predict  -- main inference endpoint
    POST /         -- mirror of /predict for evaluators that POST to root
    GET  /health   -- version, uptime, and cache stats
    GET  /         -- liveness probe

The engine and bounded LRU predictor are constructed inside a FastAPI
``lifespan`` rather than at module import time. Two reasons:

1. Importing ``app.main`` (e.g. for tests, tooling, or ``--help``) no
   longer requires a valid ``rules.yaml`` to be discoverable on disk.
2. Configuration knobs (rules path, cache size, log level) are read from
   environment variables via :class:`app.settings.Settings` at startup
   and are exposed to handlers through dependency injection
   (``Depends(get_predictor)``), which makes them easy to mock in tests.

Every request emits a structured log line with a request id, case count,
prior count, and elapsed milliseconds, which is the surface a deploy
operator would use to debug evaluator timeouts.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Request

from app.config import load_config
from app.models import (
    HealthResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
)
from app.rule_engine import CachedPredictor, RuleEngine, create_cached_predictor
from app.settings import Settings

__version__ = "1.1.0"

log = logging.getLogger("relevant-priors")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the engine, cache, and settings once at startup.

    Stored on ``app.state`` so handlers can pull them via ``Depends``.
    """
    settings = Settings.from_env()

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

    config = load_config(settings.rules_config_path)
    engine = RuleEngine(config)
    predictor = create_cached_predictor(engine, maxsize=settings.cache_max_size)

    app.state.settings = settings
    app.state.engine = engine
    app.state.predictor = predictor
    app.state.start_time = time.time()

    log.info(
        "startup version=%s cache_max=%d rules_path=%s log_level=%s",
        __version__,
        settings.cache_max_size,
        settings.rules_config_path or "<default>",
        settings.log_level,
    )

    try:
        yield
    finally:
        log.info(
            "shutdown cache=%s",
            predictor.cache_stats,
        )
        predictor.clear_cache()


app = FastAPI(
    title="relevant-priors",
    version=__version__,
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def get_predictor(request: Request) -> CachedPredictor:
    """Yield the per-process cached predictor.

    Wraps :class:`CachedPredictor` so request handlers can be tested with
    a fake predictor by overriding this dependency in :func:`app.dependency_overrides`.
    """
    return request.app.state.predictor


def get_settings(request: Request) -> Settings:
    """Yield the parsed startup settings (read-only at runtime)."""
    return request.app.state.settings


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
def health(
    request: Request,
    predictor: CachedPredictor = Depends(get_predictor),
) -> HealthResponse:
    """Health check with version, uptime, and cache statistics."""
    uptime = round(time.time() - request.app.state.start_time, 2)
    return HealthResponse(
        version=__version__,
        uptime_seconds=uptime,
        cache_stats=predictor.cache_stats,
    )


@app.get("/")
def root() -> dict:
    """Liveness probe used by Render/Procfile-style platform health checks."""
    return {"status": "ok", "service": "relevant-priors", "version": __version__}


@app.post("/predict", response_model=PredictResponse)
def predict(
    body: PredictRequest,
    predictor: CachedPredictor = Depends(get_predictor),
) -> PredictResponse:
    """Main prediction endpoint.

    Receives one or more patient cases, each with a current study and a
    list of prior studies, and returns one boolean prediction for every
    prior. The order of predictions matches the order of priors in the
    request, so a downstream caller can zip them deterministically.
    """
    req_id = str(uuid.uuid4())[:8]
    total_priors = sum(len(c.prior_studies) for c in body.cases)
    log.info(
        "req=%s cases=%d priors=%d", req_id, len(body.cases), total_priors
    )

    t0 = time.perf_counter()
    predictions: list[Prediction] = []

    for case in body.cases:
        cur_desc = case.current_study.study_description
        for prior in case.prior_studies:
            predictions.append(
                Prediction(
                    case_id=case.case_id,
                    study_id=prior.study_id,
                    predicted_is_relevant=predictor.predict(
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
        predictor.cache_stats,
    )

    return PredictResponse(predictions=predictions)


@app.post("/", response_model=PredictResponse)
def predict_root(
    body: PredictRequest,
    predictor: CachedPredictor = Depends(get_predictor),
) -> PredictResponse:
    """Mirror of ``/predict`` for evaluators that POST to the root."""
    return predict(body, predictor)
