from app import corpus
from app.config import DOC_TYPES


def test_generate_is_deterministic():
    a = corpus.generate(20, seed=5)
    b = corpus.generate(20, seed=5)
    assert a.equals(b)


def test_all_classes_present_and_balanced():
    df = corpus.generate(30, seed=1)
    counts = df["label"].value_counts()
    assert set(counts.index) == set(DOC_TYPES)
    assert (counts == 30).all()


def test_render_example_contains_type_markers():
    pay = corpus.render_example("pay_stub", seed=3)
    assert "EARNINGS STATEMENT" in pay
    loan = corpus.render_example("loan_application", seed=3)
    assert "LOAN APPLICATION" in loan
