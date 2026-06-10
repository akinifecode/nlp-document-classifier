"""FastAPI service for document classification + entity extraction.

Endpoints
---------
* ``GET  /health``     — liveness + whether a model is loaded.
* ``GET  /model/info`` — classifier classes.
* ``POST /train``      — train on synthetic data, persist, return metrics.
* ``POST /classify``   — classify document text only.
* ``POST /extract``    — extract entities only.
* ``POST /process``    — classify + extract in one call.
* ``GET  /evaluate``   — per-class precision/recall/F1 on a fresh corpus.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import __version__
from .config import get_settings
from .schemas import (
    ClassificationResult,
    EvaluateResponse,
    ExtractResponse,
    HealthResponse,
    ModelInfo,
    ProcessResponse,
    TextRequest,
    TrainResponse,
)
from .service import DocumentService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = DocumentService(get_settings())
    service.ensure_model()  # train or load on startup
    app.state.service = service
    yield


app = FastAPI(
    title="NLP Document Classifier",
    version=__version__,
    description=(
        "Classifies financial/mortgage documents (loan applications, pay stubs, "
        "bank statements, tax returns, IDs, utility bills) and extracts structured "
        "entities with PII masking."
    ),
    lifespan=lifespan,
)


def _service() -> DocumentService:
    return app.state.service


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(version=__version__, classifier_fitted=_service().classifier is not None)


@app.get("/model/info", response_model=ModelInfo, tags=["system"])
def model_info() -> ModelInfo:
    return ModelInfo(**_service().info())


@app.post("/train", response_model=TrainResponse, tags=["model"])
def train() -> TrainResponse:
    """Train the classifier on freshly generated data and persist it."""
    metrics = _service().train()
    return TrainResponse(status="trained", **metrics)


@app.post("/classify", response_model=ClassificationResult, tags=["nlp"])
def classify(req: TextRequest) -> ClassificationResult:
    """Classify a document's type with a confidence score."""
    result = _service().classify(req.text)
    return ClassificationResult(**result.__dict__)


@app.post("/extract", response_model=ExtractResponse, tags=["nlp"])
def extract(req: TextRequest) -> ExtractResponse:
    """Extract structured entities (SSNs and account numbers are masked)."""
    svc = _service()
    entities = svc.extract(req.text)
    grouped = svc.extractor.extract_grouped(req.text)
    return ExtractResponse(entities=[e.__dict__ for e in entities], grouped=grouped)


@app.post("/process", response_model=ProcessResponse, tags=["nlp"])
def process(req: TextRequest) -> ProcessResponse:
    """Classify a document and extract its entities in one call."""
    result = _service().process(req.text)
    return ProcessResponse(
        classification=ClassificationResult(**result.classification.__dict__),
        entities=[e.__dict__ for e in result.entities],
    )


@app.get("/evaluate", response_model=EvaluateResponse, tags=["model"])
def evaluate() -> EvaluateResponse:
    """Per-class precision/recall/F1 on a fresh synthetic corpus."""
    return EvaluateResponse(**_service().evaluate())
