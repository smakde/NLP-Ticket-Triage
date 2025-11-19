"""Tests for NLP Ticket Triage API."""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

SAMPLE_TICKETS = {
    "billing": "My card was charged twice for the same invoice. Please issue a refund.",
    "bug":     "The app crashes every time I try to upload a file. Error code 500.",
    "login":   "I can't reset my password. The reset email never arrives.",
    "feature": "It would be great if you could add dark mode to the dashboard.",
    "shipping":"My package tracking hasn't updated in 5 days. Order #12345.",
    "other":   "Just wanted to say your support team is amazing!",
}


# ── Health ────────────────────────────────────────────────────────────────────

def test_health_returns_200():
    r = client.get("/health")
    assert r.status_code == 200

def test_health_status_ok():
    r = client.get("/health")
    assert r.json()["status"] == "ok"

def test_health_has_model_version():
    r = client.get("/health")
    assert "model_version" in r.json()


# ── Root + favicon ────────────────────────────────────────────────────────────

def test_root_redirects():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (301, 302, 307, 308)

def test_favicon_no_error():
    r = client.get("/favicon.ico")
    assert r.status_code == 204


# ── Predict — response shape ───────────────────────────────────────────────────

def test_predict_returns_200():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["billing"]})
    assert r.status_code == 200

def test_predict_response_keys():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["bug"]})
    keys = set(r.json().keys())
    assert keys == {"topic", "sentiment", "probs", "latency_ms", "model_version"}

def test_predict_topic_has_label_and_score():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["billing"]})
    topic = r.json()["topic"]
    assert "label" in topic
    assert "score" in topic
    assert 0.0 <= topic["score"] <= 1.0

def test_predict_sentiment_has_label_and_score():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["billing"]})
    sent = r.json()["sentiment"]
    assert sent["label"] in {"neg", "neu", "pos"}
    assert 0.0 <= sent["score"] <= 1.0

def test_predict_probs_has_both_keys():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["bug"]})
    probs = r.json()["probs"]
    assert "topic" in probs
    assert "sentiment" in probs

def test_predict_topic_label_valid():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["bug"]})
    valid = {"login", "billing", "bug", "feature", "shipping", "other"}
    assert r.json()["topic"]["label"] in valid

def test_predict_latency_ms_non_negative():
    r = client.post("/predict", json={"text": "test"})
    assert r.json()["latency_ms"] >= 0


# ── Predict — mock heuristic routing ──────────────────────────────────────────

def test_predict_billing_ticket():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["billing"]})
    assert r.json()["topic"]["label"] == "billing"

def test_predict_bug_ticket():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["bug"]})
    assert r.json()["topic"]["label"] == "bug"

def test_predict_login_ticket():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["login"]})
    assert r.json()["topic"]["label"] == "login"

def test_predict_shipping_ticket():
    r = client.post("/predict", json={"text": SAMPLE_TICKETS["shipping"]})
    assert r.json()["topic"]["label"] == "shipping"

def test_predict_negative_sentiment():
    r = client.post("/predict", json={"text": "This is broken and not working at all!"})
    assert r.json()["sentiment"]["label"] == "neg"

def test_predict_positive_sentiment():
    r = client.post("/predict", json={"text": "Thanks! Great support, love the product!"})
    assert r.json()["sentiment"]["label"] == "pos"


# ── PII redaction ─────────────────────────────────────────────────────────────

def test_predict_with_email_in_text():
    """Should not crash — PII gets redacted before inference."""
    r = client.post("/predict", json={"text": "Email me at user@example.com about my refund."})
    assert r.status_code == 200

def test_predict_with_phone_in_text():
    r = client.post("/predict", json={"text": "Call me at 555-123-4567 to discuss this bug."})
    assert r.status_code == 200

def test_predict_with_ticket_id_in_text():
    r = client.post("/predict", json={"text": "This is regarding TKT-00123 from last week."})
    assert r.status_code == 200


# ── Edge cases ────────────────────────────────────────────────────────────────

def test_predict_empty_text():
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 200

def test_predict_very_long_text():
    long_text = "This is a bug report. " * 200
    r = client.post("/predict", json={"text": long_text})
    assert r.status_code == 200

def test_predict_missing_text_field():
    r = client.post("/predict", json={})
    assert r.status_code == 422
