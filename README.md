# NLP Document Classifier

> Classifies financial/mortgage documents into types **and** extracts structured entities with
> **PII masking** — TF-IDF + Logistic Regression for classification, robust regex/heuristics for
> extraction, served over a FastAPI REST API.

Automates the first pass of document processing in a mortgage/lending workflow: figure out *what*
a document is, then pull out the structured fields that matter — while masking sensitive
identifiers (SSNs, account numbers) by default.

[![CI](https://github.com/akinifecode/nlp-document-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/akinifecode/nlp-document-classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## What this demonstrates

An **NLP-based document classification and extraction pipeline** for automating processing of
mortgage applications and compliance documents. It showcases:

- A **text-classification** model (TF-IDF n-grams → calibrated Logistic Regression) over 7 financial
  document types, with confidence scoring for routing low-confidence docs to manual review.
- **Information extraction** of names, SSNs, account/ID numbers, emails, phones, dates, amounts, and
  employers via robust regex + label heuristics, with ISO date normalisation.
- **PII safety by default** — SSNs and account numbers are masked to their last four digits; the raw
  value never leaves the extractor.
- Proper **per-class evaluation** (precision/recall/F1), a CLI, FastAPI service, Docker, and CI.

---

## Document types

`loan_application` · `pay_stub` · `bank_statement` · `tax_return` · `id_document` ·
`drivers_license` · `utility_bill`

---

## Architecture

```
   raw document text
          │
          ├──────────────► TF-IDF (1-2 grams) ─► Logistic Regression ─► doc_type + confidence
          │
          └──────────────► Regex / heuristic extractor ─► entities
                                                          (SSN & account → masked ****1234)
          │
          ▼
   { classification, entities[] }   ── FastAPI · CLI · joblib-persisted model
```

---

## Tech stack

**Python 3.10+** · **scikit-learn** (TF-IDF + LogisticRegression) · **python-dateutil** ·
**NumPy** · **pandas** · **FastAPI** · **Pydantic v2** · **pytest** · **Docker** · **GitHub Actions**

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train + print a per-class report
python -m app.cli train

# Process a document (classify + extract)
python -m app.cli process --file sample_docs/loan_application.txt

# Or run the API (trains a model on startup)
uvicorn app.main:app --reload --port 8000     # http://localhost:8000/docs
```

### Example: classify + extract

```bash
curl -s localhost:8000/process -H 'content-type: application/json' -d '{
  "text": "EARNINGS STATEMENT - Globex Corp\nEmployee: Maria Garcia\nSSN: 412-55-6789\nGross Pay: $4,250\nDirect Deposit Account: 80451239\n"
}' | jq
```

```json
{
  "classification": {"doc_type": "pay_stub", "confidence": 0.96, "scores": {"pay_stub": 0.96, "...": 0.0}},
  "entities": [
    {"type": "person_name", "value": "Maria Garcia", "masked": false},
    {"type": "ssn", "value": "***-**-6789", "masked": true},
    {"type": "account_number", "value": "****1239", "masked": true},
    {"type": "amount", "value": "$4,250", "masked": false}
  ]
}
```

Note the SSN and account number are **masked** — the raw values never appear in the response.

---

## API reference

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Liveness + whether a model is loaded |
| `GET`  | `/model/info` | Classifier classes |
| `POST` | `/train` | Train on synthetic data, persist, return metrics |
| `POST` | `/classify` | Classify document text → `{doc_type, confidence, scores}` |
| `POST` | `/extract` | Extract entities (SSN/account masked) |
| `POST` | `/process` | Classify **and** extract in one call |
| `GET`  | `/evaluate` | Per-class precision/recall/F1 on a fresh corpus |

Interactive OpenAPI docs at `/docs`.

---

## How it works

1. **Corpus** (`app/corpus.py`) — deterministic, templated documents per type with injected
   entities. Distinct field labels per template give the classifier a learnable signal; the
   injected entities exercise the extractor.
2. **Classifier** (`app/classifier.py`) — `TfidfVectorizer` (1–2 grams) → `LogisticRegression`,
   returning the predicted type, a confidence, and the full probability distribution.
3. **Extractor** (`app/extractor.py`) — regex + label heuristics for each entity type. SSNs and
   account numbers are masked to their last four digits; dates are normalised to ISO-8601.
4. **Pipeline** (`app/pipeline.py`) — composes the two into a single `process(text)` step.

### Evaluation

On a stratified held-out split (120 samples × 7 classes), the classifier scores **~1.00 accuracy**
on the synthetic corpus (the templates are highly separable — the value here is the end-to-end
plumbing and the extraction/masking, not a hard classification task). Reproduce:

```bash
python -m app.cli train      # prints per-class precision / recall / f1 / support
```

> The synthetic corpus is intentionally clean. On messy real-world scans you'd add OCR, a
> transformer encoder, and a model-based NER stage — see *Future work*.

---

## Project structure

```
nlp-document-classifier/
├── app/
│   ├── config.py        # document types, hyperparameters
│   ├── corpus.py        # synthetic templated document generator
│   ├── classifier.py    # TF-IDF + Logistic Regression
│   ├── extractor.py     # regex entity extraction + PII masking
│   ├── pipeline.py      # classify + extract
│   ├── service.py       # train / evaluate / process orchestration
│   ├── schemas.py       # Pydantic models
│   ├── cli.py           # train / evaluate / process CLI
│   └── main.py          # FastAPI app
├── sample_docs/         # example pay stub + loan application
├── tests/               # pytest suite (offline)
├── Dockerfile · docker-compose.yml · Makefile
└── .github/workflows/ci.yml
```

---

## Testing

```bash
pytest        # or: make test
```

CI runs the suite on Python 3.10 / 3.11 / 3.12 plus a `ruff` lint. Tests explicitly assert that
**raw SSNs never appear** in extractor output — a guardrail against PII leaks.

---

## Run with Docker

```bash
docker compose up --build        # API on http://localhost:8000
```

---

## Future work

- OCR front-end (Tesseract) so real scanned PDFs/images can be processed.
- Swap the TF-IDF classifier for a transformer encoder; add model-based NER (spaCy / a fine-tuned
  encoder) for messier extraction.
- Plug in an LLM (e.g. the latest Claude models) for hard, low-confidence extraction with schema-
  constrained structured output.
- Confidence-thresholded routing to a human-review queue.

---

## License

MIT © 2026 Ifeoluwa Jeffrey Akinluyi
