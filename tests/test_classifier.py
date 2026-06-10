from sklearn.model_selection import train_test_split

from app import corpus
from app.classifier import DocumentClassifier


def _split(seed=42):
    df = corpus.generate(80, seed=seed)
    return train_test_split(
        df["text"].tolist(), df["label"].tolist(),
        test_size=0.25, stratify=df["label"].tolist(), random_state=seed,
    )


def test_fit_and_high_accuracy():
    x_train, x_test, y_train, y_test = _split()
    clf = DocumentClassifier().fit(x_train, y_train)
    preds = clf.predict_batch(x_test)
    accuracy = sum(p == y for p, y in zip(preds, y_test, strict=True)) / len(y_test)
    assert accuracy > 0.9  # templated documents are highly separable


def test_predict_returns_confidence_and_distribution():
    x_train, _, y_train, _ = _split()
    clf = DocumentClassifier().fit(x_train, y_train)
    result = clf.predict(corpus.render_example("tax_return", seed=2))
    assert result.doc_type == "tax_return"
    assert 0.0 <= result.confidence <= 1.0
    assert abs(sum(result.scores.values()) - 1.0) < 1e-6


def test_save_load_round_trip(tmp_path):
    x_train, x_test, y_train, _ = _split()
    clf = DocumentClassifier().fit(x_train, y_train)
    path = tmp_path / "clf.joblib"
    clf.save(path)

    loaded = DocumentClassifier.load(path)
    assert loaded.predict_batch(x_test) == clf.predict_batch(x_test)


def test_unfitted_raises():
    try:
        DocumentClassifier().predict("hello")
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")
