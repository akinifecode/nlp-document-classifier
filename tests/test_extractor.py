from app.extractor import EntityExtractor

SAMPLE = (
    "Applicant Name: David Okafor\n"
    "Social Security Number: 305-22-1187\n"
    "Account Number: 80451239\n"
    "Email: david.okafor@example.com   Phone: (404) 555-2310\n"
    "Loan Amount Requested: $325,000\n"
    "Application Date: 02/09/2024\n"
    "Employer: Acme Manufacturing\n"
)


def _values(entities, etype):
    return [e.value for e in entities if e.type == etype]


def test_ssn_is_masked_and_raw_absent():
    entities = EntityExtractor().extract(SAMPLE)
    ssns = _values(entities, "ssn")
    assert ssns == ["***-**-1187"]
    # The raw SSN must never appear in any extracted value.
    assert all("305-22-1187" not in e.value for e in entities)


def test_account_number_masked_to_last_four():
    entities = EntityExtractor().extract(SAMPLE)
    assert _values(entities, "account_number") == ["****1239"]


def test_dates_normalised_to_iso():
    entities = EntityExtractor().extract(SAMPLE)
    assert "2024-02-09" in _values(entities, "date")


def test_email_phone_amount_name_employer():
    entities = EntityExtractor().extract(SAMPLE)
    assert _values(entities, "email") == ["david.okafor@example.com"]
    assert _values(entities, "phone") == ["(404) 555-2310"]
    assert "$325,000" in _values(entities, "amount")
    assert "David Okafor" in _values(entities, "person_name")
    assert "Acme Manufacturing" in _values(entities, "employer")


def test_masked_flag_set_for_sensitive_entities():
    entities = EntityExtractor().extract(SAMPLE)
    masked_types = {e.type for e in entities if e.masked}
    assert masked_types == {"ssn", "account_number"}


def test_grouped_view():
    grouped = EntityExtractor().extract_grouped(SAMPLE)
    assert grouped["ssn"] == ["***-**-1187"]
    assert "email" in grouped
