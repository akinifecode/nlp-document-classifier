"""Deterministic synthetic corpus of financial/mortgage documents.

Each document type is rendered from a realistic template with injected entities
(names, SSNs, dates, amounts, account numbers, etc.). The distinct field labels
and vocabulary per template give the classifier a real signal to learn, while the
injected entities exercise the extractor. Everything is seeded for reproducibility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DOC_TYPES

FIRST_NAMES = ["James", "Maria", "David", "Linda", "Robert", "Patricia", "John",
               "Jennifer", "Michael", "Elizabeth", "William", "Susan", "Chidi", "Aisha"]
LAST_NAMES = ["Smith", "Johnson", "Williams", "Brown", "Garcia", "Miller", "Davis",
              "Okafor", "Nguyen", "Patel", "Hernandez", "Wilson", "Adeyemi", "Khan"]
EMPLOYERS = ["Northwind Logistics", "Acme Manufacturing", "Globex Corp", "Initech Systems",
             "Umbrella Health", "Stark Industries", "Wayne Enterprises", "Hooli Inc"]
BANKS = ["First National Bank", "Citizens Trust", "Pacific Savings", "Liberty Credit Union"]
UTILITIES = ["Metro Power & Light", "City Water Authority", "Cascade Gas Co", "Sunrise Electric"]
STATES = ["California", "Texas", "New York", "Florida", "Georgia", "Illinois"]
STATE_ABBR = ["CA", "TX", "NY", "FL", "GA", "IL"]
STREETS = ["Maple", "Oak", "Pine", "Cedar", "Elm", "Washington", "Lincoln", "Sunset"]
CITIES = ["Springfield", "Riverside", "Fairview", "Madison", "Georgetown", "Clinton"]


def _name(rng):
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def _ssn(rng):
    return f"{rng.integers(100, 900):03d}-{rng.integers(10, 99):02d}-{rng.integers(1000, 9999):04d}"


def _date(rng):
    return f"{rng.integers(1, 13):02d}/{rng.integers(1, 29):02d}/{rng.integers(1985, 2024):04d}"


def _amount(rng, lo=1000, hi=95000):
    return f"{rng.integers(lo, hi):,}"


def _account(rng):
    return f"{rng.integers(10_000_000, 99_999_999)}"


def _email(name):
    first, last = name.lower().split()
    return f"{first}.{last}@example.com"


def _phone(rng):
    return f"({rng.integers(200, 999)}) {rng.integers(200, 999)}-{rng.integers(1000, 9999)}"


def _address(rng):
    i = int(rng.integers(0, len(STATE_ABBR)))
    return (f"{rng.integers(100, 9999)} {rng.choice(STREETS)} St, "
            f"{rng.choice(CITIES)}, {STATE_ABBR[i]} {rng.integers(10000, 99999)}")


def _render(doc_type: str, rng) -> str:
    name = _name(rng)
    if doc_type == "loan_application":
        return (
            "UNIFORM RESIDENTIAL LOAN APPLICATION\n"
            f"Applicant Name: {name}\n"
            f"Social Security Number: {_ssn(rng)}\n"
            f"Date of Birth: {_date(rng)}\n"
            f"Loan Amount Requested: ${_amount(rng, 80000, 750000)}\n"
            f"Property Address: {_address(rng)}\n"
            f"Email: {_email(name)}   Phone: {_phone(rng)}\n"
            f"Employer: {rng.choice(EMPLOYERS)}\n"
            f"Annual Income: ${_amount(rng, 40000, 250000)}\n"
            f"Application Date: {_date(rng)}\n"
            "Loan Type: Conventional 30-year fixed mortgage. Requested term in months: 360.\n"
        )
    if doc_type == "pay_stub":
        return (
            f"EARNINGS STATEMENT - {rng.choice(EMPLOYERS)}\n"
            f"Employee: {name}\n"
            f"SSN: {_ssn(rng)}\n"
            f"Pay Period: {_date(rng)} to {_date(rng)}\n"
            f"Gross Pay: ${_amount(rng, 2000, 9000)}\n"
            f"Federal Income Tax Withheld: ${_amount(rng, 200, 1800)}\n"
            f"Net Pay: ${_amount(rng, 1500, 7000)}\n"
            f"Direct Deposit Account: {_account(rng)}\n"
            f"Year-to-Date Gross Earnings: ${_amount(rng, 20000, 120000)}\n"
        )
    if doc_type == "bank_statement":
        return (
            f"{rng.choice(BANKS)} - MONTHLY ACCOUNT STATEMENT\n"
            f"Account Holder: {name}\n"
            f"Account Number: {_account(rng)}\n"
            f"Statement Period: {_date(rng)} - {_date(rng)}\n"
            f"Beginning Balance: ${_amount(rng)}\n"
            f"Total Deposits: ${_amount(rng)}\n"
            f"Total Withdrawals: ${_amount(rng)}\n"
            f"Ending Balance: ${_amount(rng)}\n"
            f"Customer Service: {_phone(rng)}\n"
        )
    if doc_type == "tax_return":
        return (
            "FORM 1040 - U.S. INDIVIDUAL INCOME TAX RETURN\n"
            f"Taxpayer Name: {name}\n"
            f"SSN: {_ssn(rng)}\n"
            f"Tax Year: {rng.integers(2015, 2024)}\n"
            "Filing Status: Single\n"
            f"Wages, Salaries, and Tips: ${_amount(rng, 30000, 200000)}\n"
            f"Adjusted Gross Income: ${_amount(rng, 28000, 195000)}\n"
            f"Total Tax: ${_amount(rng, 2000, 40000)}\n"
            f"Refund Amount: ${_amount(rng, 100, 9000)}\n"
            f"Date Filed: {_date(rng)}\n"
        )
    if doc_type == "id_document":
        return (
            "DEPARTMENT OF STATE - IDENTIFICATION CARD\n"
            f"Full Name: {name}\n"
            f"Date of Birth: {_date(rng)}\n"
            f"Identification Number: ID{rng.integers(1000000, 9999999)}\n"
            f"Address: {_address(rng)}\n"
            f"Issue Date: {_date(rng)}   Expiration Date: {_date(rng)}\n"
            "Sex: M   Height: 5-10   Eyes: BRO\n"
        )
    if doc_type == "drivers_license":
        return (
            f"{rng.choice(STATES)} DRIVER LICENSE\n"
            f"Name: {name}\n"
            f"DL Number: D{rng.integers(1000000, 9999999)}\n"
            f"DOB: {_date(rng)}\n"
            f"Address: {_address(rng)}\n"
            f"Class: C   Issued: {_date(rng)}   Expires: {_date(rng)}\n"
            "Restrictions: NONE   Endorsements: NONE\n"
        )
    if doc_type == "utility_bill":
        return (
            f"{rng.choice(UTILITIES)} - MONTHLY UTILITY BILL\n"
            f"Service Address: {_address(rng)}\n"
            f"Account Holder: {name}\n"
            f"Account Number: {_account(rng)}\n"
            f"Billing Date: {_date(rng)}   Due Date: {_date(rng)}\n"
            f"Amount Due: ${_amount(rng, 50, 600)}\n"
            f"Previous Balance: ${_amount(rng, 0, 400)}\n"
            f"Customer Phone: {_phone(rng)}\n"
        )
    raise ValueError(f"Unknown doc_type: {doc_type}")


def render_example(doc_type: str, seed: int = 0) -> str:
    """Render a single document of the given type (handy for demos/tests)."""
    return _render(doc_type, np.random.default_rng(seed))


def generate(samples_per_class: int = 120, seed: int = 42) -> pd.DataFrame:
    """Generate a labelled corpus as a DataFrame with ``text`` and ``label`` columns."""
    rng = np.random.default_rng(seed)
    rows = []
    for doc_type in DOC_TYPES:
        for _ in range(samples_per_class):
            rows.append({"text": _render(doc_type, rng), "label": doc_type})
    frame = pd.DataFrame(rows)
    return frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
