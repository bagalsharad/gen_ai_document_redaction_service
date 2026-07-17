"""Unit tests for the deterministic regex/checksum detectors."""

from redaction_mcp.redaction.patterns import (
    _is_valid_aba_routing_number,
    _luhn_is_valid,
    detect_bank_account_numbers,
    detect_card_numbers,
    detect_emails,
    detect_routing_numbers,
    detect_ssn_and_tax_id,
)


def test_ssn_detected():
    spans = detect_ssn_and_tax_id("SSN: 512-33-8890 on file.")
    assert len(spans) == 1
    assert spans[0].raw_value == "512-33-8890"
    assert spans[0].confidence >= 0.95


def test_ein_detected_and_distinguished_from_ssn():
    spans = detect_ssn_and_tax_id("EIN 84-1923456 registered.")
    assert len(spans) == 1
    assert spans[0].entity_type.value == "TAX_ID"


def test_aba_checksum_valid_and_invalid():
    assert _is_valid_aba_routing_number("026009593") is True
    assert _is_valid_aba_routing_number("123456789") is False


def test_routing_number_labeled_gets_high_confidence_when_checksum_passes():
    spans = detect_routing_numbers("Routing Number: 026009593")
    assert len(spans) == 1
    assert spans[0].confidence > 0.9


def test_routing_number_labeled_but_bad_checksum_gets_low_confidence():
    spans = detect_routing_numbers("Routing Number: 123456789")
    assert len(spans) == 1
    assert spans[0].confidence < 0.6


def test_bare_9_digit_routing_number_requires_valid_checksum():
    # A bare 9-digit run with a bad checksum should not be flagged at all --
    # too weak a signal on its own (looks like a random ID/phone-like string).
    spans = detect_routing_numbers("Reference code 987654321 for this ticket.")
    assert spans == []
    # But a bare run that *does* pass the ABA checksum is worth flagging,
    # just at reduced confidence since it has no label.
    spans = detect_routing_numbers("Wire instructions include 026009593 for reference.")
    assert len(spans) == 1
    assert 0.6 < spans[0].confidence < 0.9


def test_bank_account_requires_label():
    spans = detect_bank_account_numbers("Account Number: 00293841127")
    assert len(spans) == 1
    assert spans[0].raw_value == "00293841127"


def test_luhn_validation():
    assert _luhn_is_valid("4111111111111111") is True
    assert _luhn_is_valid("4111111111111112") is False


def test_card_number_detection_ignores_invalid_luhn():
    spans = detect_card_numbers("Card 4111 1111 1111 1111 charged; ref 1234 5678 9012 3456")
    values = {s.raw_value.replace(" ", "") for s in spans}
    assert "4111111111111111" in values
    assert "1234567890123456" not in values  # fails Luhn, correctly not flagged


def test_email_detection():
    spans = detect_emails("Contact jane.doe@bank-example.com for details.")
    assert len(spans) == 1
    assert spans[0].raw_value == "jane.doe@bank-example.com"
