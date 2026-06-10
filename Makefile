.PHONY: install test run train evaluate process lint docker-build docker-run clean

install:
	python -m pip install -r requirements.txt

test:
	pytest

run:
	uvicorn app.main:app --reload --port 8000

train:
	python -m app.cli train

evaluate:
	python -m app.cli evaluate

process:
	python -m app.cli process --file sample_docs/loan_application.txt

lint:
	ruff check app tests

docker-build:
	docker build -t nlp-document-classifier .

docker-run:
	docker run --rm -p 8000:8000 nlp-document-classifier

clean:
	rm -rf .data .pytest_cache .ruff_cache **/__pycache__
