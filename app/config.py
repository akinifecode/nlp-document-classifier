"""Runtime configuration, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# Document types the classifier recognises.
DOC_TYPES: tuple[str, ...] = (
    "loan_application",
    "pay_stub",
    "bank_statement",
    "tax_return",
    "id_document",
    "drivers_license",
    "utility_bill",
)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Model + corpus hyperparameters."""

    min_confidence: float = field(default_factory=lambda: _env_float("MIN_CONFIDENCE", 0.0))
    samples_per_class: int = field(default_factory=lambda: _env_int("SAMPLES_PER_CLASS", 120))
    test_size: float = field(default_factory=lambda: _env_float("TEST_SIZE", 0.25))
    seed: int = field(default_factory=lambda: _env_int("SEED", 42))
    data_dir: str = field(default_factory=lambda: os.environ.get("DATA_DIR", ".data"))

    @property
    def model_path(self) -> Path:
        return Path(self.data_dir) / "classifier.joblib"


@lru_cache
def get_settings() -> Settings:
    return Settings()
