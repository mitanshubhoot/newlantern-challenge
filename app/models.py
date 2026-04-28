"""
Pydantic models matching the public API contract.

Every field that crosses the wire is declared and typed here, so the API
surface is in one place and FastAPI can return RFC-compliant 422s for
malformed input.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class StudyInfo(BaseModel):
    """A single radiology study (current or prior).

    ``study_date`` is part of the contract and is parsed/validated, but it
    is not consumed during inference. See ``rule_engine`` for the rationale.
    """

    model_config = ConfigDict(extra="ignore")

    study_id: str
    study_description: str
    study_date: str


class CaseRequest(BaseModel):
    """One patient case: a current study and its priors."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    patient_id: str | None = None
    patient_name: str | None = None
    current_study: StudyInfo
    prior_studies: list[StudyInfo]


class PredictRequest(BaseModel):
    """Top-level request body for ``POST /predict``."""

    model_config = ConfigDict(extra="ignore")

    challenge_id: str | None = None
    schema_version: int | None = None
    generated_at: str | None = None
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
