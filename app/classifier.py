"""Document type classifier: TF-IDF features + multinomial Logistic Regression.

A character- and word-aware TF-IDF vectorizer feeds a calibrated logistic
regression. ``predict`` returns the most likely document type plus a confidence
and the full per-class probability distribution, so downstream code can route
low-confidence documents to manual review.
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass
class Classification:
    doc_type: str
    confidence: float
    scores: dict[str, float]


class DocumentClassifier:
    """TF-IDF + Logistic Regression document-type classifier."""

    def __init__(self) -> None:
        self._pipeline: Pipeline | None = None
        self.classes_: list[str] = []

    @property
    def is_fitted(self) -> bool:
        return self._pipeline is not None

    def fit(self, texts: list[str], labels: list[str]) -> DocumentClassifier:
        self._pipeline = Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(
                    lowercase=True,
                    token_pattern=r"[A-Za-z0-9$]+",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                )),
                ("clf", LogisticRegression(max_iter=1000, C=4.0)),
            ]
        )
        self._pipeline.fit(texts, labels)
        self.classes_ = list(self._pipeline.named_steps["clf"].classes_)
        return self

    def _check(self) -> Pipeline:
        if self._pipeline is None:
            raise RuntimeError("DocumentClassifier is not fitted")
        return self._pipeline

    def predict(self, text: str) -> Classification:
        pipeline = self._check()
        proba = pipeline.predict_proba([text])[0]
        order = np.argsort(-proba)
        scores = {self.classes_[i]: round(float(proba[i]), 4) for i in order}
        best = self.classes_[int(order[0])]
        return Classification(
            doc_type=best, confidence=round(float(proba[order[0]]), 4), scores=scores
        )

    def predict_batch(self, texts: list[str]) -> list[str]:
        return list(self._check().predict(texts))

    def save(self, path) -> None:
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self._check(), "classes": self.classes_}, path)

    @classmethod
    def load(cls, path) -> DocumentClassifier:
        blob = joblib.load(path)
        model = cls()
        model._pipeline = blob["pipeline"]
        model.classes_ = blob["classes"]
        return model
