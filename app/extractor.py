"""Rule-based structured entity extraction with PII masking.

Pulls names, SSNs, account/ID numbers, emails, phones, dates, currency amounts,
and employers from document text using robust regexes and label heuristics. Dates
are normalised to ISO-8601. **Sensitive identifiers (SSNs and account numbers)
are masked to their last four digits** — the raw value never appears in the
output, which is the safe default for any pipeline that logs or stores results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from dateutil import parser as date_parser

NAME_LABEL = re.compile(
    r"(?:Applicant Name|Account Holder|Taxpayer Name|Full Name|Employee|Name)\s*:\s*"
    r"([A-Z][a-zA-Z'’]+\s+[A-Z][a-zA-Z'’]+)"
)
SSN_RE = re.compile(r"\b(\d{3})-(\d{2})-(\d{4})\b")
ACCOUNT_RE = re.compile(r"(?:Account Number|Direct Deposit Account)\s*:\s*(\d{6,})")
ID_RE = re.compile(r"\b(?:ID\d{6,}|D\d{7})\b")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\(\d{3}\)\s*\d{3}-\d{4}")
AMOUNT_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d{2})?")
DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
EMPLOYER_RE = re.compile(r"Employer\s*:\s*(.+)")


@dataclass
class Entity:
    type: str
    value: str
    masked: bool = False


def _mask_tail(digits: str, keep: int = 4) -> str:
    return ("*" * max(len(digits) - keep, 0)) + digits[-keep:]


def _iso_date(raw: str) -> str | None:
    try:
        return date_parser.parse(raw, dayfirst=False).date().isoformat()
    except (ValueError, OverflowError):
        return None


class EntityExtractor:
    """Regex/heuristic extractor returning typed, deduplicated entities."""

    def extract(self, text: str) -> list[Entity]:
        entities: list[Entity] = []
        seen: set[tuple[str, str]] = set()

        def add(etype: str, value: str, masked: bool = False) -> None:
            key = (etype, value)
            if value and key not in seen:
                seen.add(key)
                entities.append(Entity(type=etype, value=value, masked=masked))

        for name in NAME_LABEL.findall(text):
            add("person_name", name.strip())

        for _area, _group, serial in SSN_RE.findall(text):
            add("ssn", f"***-**-{serial}", masked=True)

        for acct in ACCOUNT_RE.findall(text):
            add("account_number", _mask_tail(acct), masked=True)

        for ident in ID_RE.findall(text):
            add("id_number", ident)

        for email in EMAIL_RE.findall(text):
            add("email", email)

        for phone in PHONE_RE.findall(text):
            add("phone", phone)

        for amount in AMOUNT_RE.findall(text):
            add("amount", amount.replace(" ", ""))

        for raw_date in DATE_RE.findall(text):
            iso = _iso_date(raw_date)
            if iso:
                add("date", iso)

        for employer in EMPLOYER_RE.findall(text):
            add("employer", employer.strip())

        return entities

    def extract_grouped(self, text: str) -> dict[str, list[str]]:
        """Return entities grouped by type: ``{type: [values...]}``."""
        grouped: dict[str, list[str]] = {}
        for ent in self.extract(text):
            grouped.setdefault(ent.type, []).append(ent.value)
        return grouped
