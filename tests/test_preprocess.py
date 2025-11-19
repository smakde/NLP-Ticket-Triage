"""Tests for PII redaction in preprocess.py."""
import pytest
from src.infer.preprocess import redact


def test_email_redacted():
    text, count = redact("Email me at user@example.com please.")
    assert "<email>" in text
    assert "user@example.com" not in text
    assert count == 1

def test_phone_redacted():
    text, count = redact("Call 555-123-4567 for support.")
    assert "<phone>" in text
    assert count == 1

def test_ticket_id_redacted():
    text, count = redact("Regarding TKT-00123 from last week.")
    assert "<ticket>" in text
    assert count == 1

def test_multiple_pii_redacted():
    text, count = redact("user@test.com called 555-999-0000 about TKT-456.")
    assert count == 3

def test_no_pii_unchanged():
    original = "My order arrived late and I am unhappy."
    text, count = redact(original)
    assert count == 0
    assert text == original

def test_redact_returns_stripped_text():
    text, _ = redact("  hello world  ")
    assert text == "hello world"

def test_case_insensitive_ticket():
    text, count = redact("See ticket TICKET-999 for details.")
    assert "<ticket>" in text
    assert count == 1
