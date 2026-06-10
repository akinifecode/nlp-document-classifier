"""NLP document classification + entity extraction for financial documents.

Classifies mortgage/financial documents into types (loan application, pay stub,
bank statement, tax return, ID, etc.) and extracts structured entities (names,
dates, amounts, account numbers, SSNs) with PII masking. Served over FastAPI and
runs fully offline.
"""

__version__ = "0.1.0"
