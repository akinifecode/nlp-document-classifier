from app import corpus
from app.classifier import DocumentClassifier
from app.extractor import EntityExtractor
from app.pipeline import DocumentPipeline


def _pipeline():
    df = corpus.generate(80, seed=42)
    clf = DocumentClassifier().fit(df["text"].tolist(), df["label"].tolist())
    return DocumentPipeline(clf, EntityExtractor())


def test_process_classifies_and_extracts_pay_stub():
    pipe = _pipeline()
    text = (
        "EARNINGS STATEMENT - Globex Corp\n"
        "Employee: Maria Garcia\n"
        "SSN: 412-55-6789\n"
        "Gross Pay: $4,250\n"
        "Direct Deposit Account: 80451239\n"
    )
    result = pipe.process(text)
    assert result.classification.doc_type == "pay_stub"
    types = {e.type for e in result.entities}
    assert {"person_name", "ssn", "account_number", "amount"} <= types
    # PII stays masked through the full pipeline.
    assert all("412-55-6789" not in e.value for e in result.entities)
