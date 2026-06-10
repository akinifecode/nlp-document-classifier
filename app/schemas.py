"""Pydantic request/response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw document text.")


class EntityModel(BaseModel):
    type: str
    value: str
    masked: bool


class ClassificationResult(BaseModel):
    doc_type: str
    confidence: float
    scores: dict[str, float]


class ExtractResponse(BaseModel):
    entities: list[EntityModel]
    grouped: dict[str, list[str]]


class ProcessResponse(BaseModel):
    classification: ClassificationResult
    entities: list[EntityModel]


class EvaluateResponse(BaseModel):
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]


class TrainResponse(BaseModel):
    status: str
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]


class ModelInfo(BaseModel):
    fitted: bool
    classes: list[str]


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    classifier_fitted: bool
