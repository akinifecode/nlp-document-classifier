"""End-to-end document processing: classify, then extract entities."""

from __future__ import annotations

from dataclasses import dataclass

from .classifier import Classification, DocumentClassifier
from .extractor import Entity, EntityExtractor


@dataclass
class ProcessResult:
    classification: Classification
    entities: list[Entity]


class DocumentPipeline:
    """Compose a classifier and an extractor into one processing step."""

    def __init__(self, classifier: DocumentClassifier, extractor: EntityExtractor) -> None:
        self.classifier = classifier
        self.extractor = extractor

    def process(self, text: str) -> ProcessResult:
        return ProcessResult(
            classification=self.classifier.predict(text),
            entities=self.extractor.extract(text),
        )
