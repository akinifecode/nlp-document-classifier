PAY_STUB = (
    "EARNINGS STATEMENT - Acme Manufacturing\n"
    "Employee: John Smith\n"
    "SSN: 222-33-4444\n"
    "Gross Pay: $5,000\n"
    "Direct Deposit Account: 12349876\n"
)


def test_health(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["classifier_fitted"] is True


def test_model_info(api_client):
    resp = api_client.get("/model/info")
    assert resp.status_code == 200
    assert len(resp.json()["classes"]) == 7


def test_classify(api_client):
    resp = api_client.post("/classify", json={"text": PAY_STUB})
    assert resp.status_code == 200
    body = resp.json()
    assert body["doc_type"] == "pay_stub"
    assert 0.0 <= body["confidence"] <= 1.0


def test_extract_masks_pii(api_client):
    resp = api_client.post("/extract", json={"text": PAY_STUB})
    assert resp.status_code == 200
    body = resp.json()
    ssns = [e["value"] for e in body["entities"] if e["type"] == "ssn"]
    assert ssns == ["***-**-4444"]
    assert all("222-33-4444" not in e["value"] for e in body["entities"])


def test_process(api_client):
    resp = api_client.post("/process", json={"text": PAY_STUB})
    assert resp.status_code == 200
    body = resp.json()
    assert body["classification"]["doc_type"] == "pay_stub"
    assert any(e["type"] == "account_number" and e["masked"] for e in body["entities"])


def test_evaluate(api_client):
    resp = api_client.get("/evaluate")
    assert resp.status_code == 200
    assert resp.json()["accuracy"] > 0.9


def test_classify_validation_rejects_empty(api_client):
    resp = api_client.post("/classify", json={"text": ""})
    assert resp.status_code == 422
