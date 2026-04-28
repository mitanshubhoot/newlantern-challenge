"""
Pydantic models matching the public API contract.

Every field that crosses the wire is declared and typed here, so the API
surface is in one place and FastAPI can return RFC-compliant 422s for
malformed input — including malformed dates.

Design notes:

* ``study_date`` is typed as ``datetime.date``. Pydantic v2 will coerce
  ISO-8601 ``YYYY-MM-DD`` strings to ``date`` objects, and reject anything
  that does not parse as a 422.
* ``generated_at`` is typed as ``datetime.datetime``. Pydantic v2 accepts
  ISO-8601 timestamps including the trailing ``Z`` UTC suffix.
* The date fields are part of the contract but intentionally not consumed
  in inference (see ``rule_engine`` for the rationale). Strict typing here
  is purely a wire-level guarantee.
* ``model_config = ConfigDict(extra="ignore")`` lets evaluators add new
  top-level fields in the future without breaking existing endpoints.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict


class StudyInfo(BaseModel):
    """A single radiology study (current or prior).

    ``study_date`` is parsed and validated as a calendar date, but it is
    not consumed during inference.
    """

    model_config = ConfigDict(extra="ignore")

    study_id: str
    study_description: str
    study_date: date


class CaseRequest(BaseModel):
    """One patient case: a current study and its priors."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    patient_id: str | None = None
    patient_name: str | None = None
    current_study: StudyInfo
    prior_studies: list[StudyInfo]


class PredictRequest(BaseModel):
    """Top-level request body for ``POST /predict``.

    ``generated_at`` is parsed as a datetime (ISO-8601, ``Z`` suffix
    accepted) but is not consumed in inference.
    """

    model_config = ConfigDict(extra="ignore")

    challenge_id: str | None = None
    schema_version: int | None = None
    generated_at: datetime | None = None
    cases: list[CaseRequest]


class Prediction(BaseModel):
    """One prediction for a prior study. ``predicted_is_relevant`` is
    serialized as a JSON boolean — never as a string.
    """

    case_id: str
    study_id: str
    predicted_is_relevant: bool


class PredictResponse(BaseModel):
    """Top-level response body for ``POST /predict``."""

    predictions: list[Prediction]


class HealthResponse(BaseModel):
    """Response body for ``GET /health``."""

    version: str
    uptime_seconds: float
    cache_stats: dict
