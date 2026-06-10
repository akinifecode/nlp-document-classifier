"""Orchestration: train/evaluate the classifier, persist it, and process docs."""

from __future__ import annotations

import logging

from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from . import corpus
from .classifier import DocumentClassifier
from .config import Settings
from .extractor import EntityExtractor
from .pipeline import DocumentPipeline, ProcessResult

logger = logging.getLogger(__name__)


def _metrics(report: dict) -> dict:
    per_class = {
        label: {
            "precision": round(stats["precision"], 4),
            "recall": round(stats["recall"], 4),
            "f1": round(stats["f1-score"], 4),
            "support": int(stats["support"]),
        }
        for label, stats in report.items()
        if label not in {"accuracy", "macro avg", "weighted avg"}
    }
    return {
        "accuracy": round(report["accuracy"], 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "per_class": per_class,
    }


class DocumentService:
    """Holds a fitted classifier + extractor and answers API requests."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.classifier: DocumentClassifier | None = None
        self.extractor = EntityExtractor()
        self.last_metrics: dict | None = None

    def ensure_model(self) -> None:
        if self.classifier is not None:
            return
        if self.settings.model_path.exists():
            try:
                self.classifier = DocumentClassifier.load(self.settings.model_path)
                logger.info("Loaded classifier from %s", self.settings.model_path)
                return
            except Exception as exc:  # pragma: no cover - corrupt artifact edge case
                logger.warning("Could not load model (%s); retraining.", exc)
        self.train()

    def train(self) -> dict:
        df = corpus.generate(self.settings.samples_per_class, self.settings.seed)
        x_train, x_test, y_train, y_test = train_test_split(
            df["text"].tolist(), df["label"].tolist(),
            test_size=self.settings.test_size, stratify=df["label"].tolist(),
            random_state=self.settings.seed,
        )
        clf = DocumentClassifier().fit(x_train, y_train)
        report = classification_report(y_test, clf.predict_batch(x_test),
                                       output_dict=True, zero_division=0)
        metrics = _metrics(report)
        clf.save(self.settings.model_path)
        self.classifier = clf
        self.last_metrics = metrics
        logger.info("Trained classifier — accuracy=%.4f", metrics["accuracy"])
        return metrics

    def evaluate(self) -> dict:
        self.ensure_model()
        assert self.classifier is not None
        df = corpus.generate(max(self.settings.samples_per_class // 2, 40), self.settings.seed + 11)
        report = classification_report(
            df["label"].tolist(), self.classifier.predict_batch(df["text"].tolist()),
            output_dict=True, zero_division=0,
        )
        metrics = _metrics(report)
        self.last_metrics = metrics
        return metrics

    def _pipeline(self) -> DocumentPipeline:
        self.ensure_model()
        assert self.classifier is not None
        return DocumentPipeline(self.classifier, self.extractor)

    def classify(self, text: str):
        return self._pipeline().classifier.predict(text)

    def extract(self, text: str):
        return self.extractor.extract(text)

    def process(self, text: str) -> ProcessResult:
        return self._pipeline().process(text)

    def info(self) -> dict:
        self.ensure_model()
        assert self.classifier is not None
        return {"fitted": self.classifier.is_fitted, "classes": self.classifier.classes_}
