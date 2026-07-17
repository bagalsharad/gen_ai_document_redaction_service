"""
Deterministic regex + checksum-validated detectors for structured financial
PII: SSNs/Tax IDs, bank account & routing numbers, and (as a bonus,
commonly-required field on trade confirmations) card numbers and emails.

Two things make this "robust" rather than naive grep:
  1. Routing numbers are validated against the real ABA checksum (mod-10
     weighted sum) -- a bare 9-digit regex match is *not* trusted at high
     confidence; it only becomes high-confidence once the checksum passes.
  2. Card numbers are validated with the Luhn algorithm for the same reason.

Every detector here is a pure function `text -> list[EntitySpan]` so the
engine can run them in a worker thread/process without any shared state.
"""

from __future__ import annotations

import re

from redaction_mcp.redaction.models import DetectorKind, EntityType
from redaction_mcp.redaction.spans import EntitySpan

# --------------------------------------------------------------------------
# SSN / Tax ID (EIN)
# --------------------------------------------------------------------------

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EIN_RE = re.compile(r"\b\d{2}-\d{7}\b")


def detect_ssn_and_tax_id(text: str) -> list[EntitySpan]:
    spans: list[EntitySpan] = []
    for match in _SSN_RE.finditer(text):
        spans.append(
            EntitySpan(
                entity_type=EntityType.SSN,
                start=match.start(),
                end=match.end(),
                confidence=0.98,
                detector=DetectorKind.REGEX,
                raw_value=match.group(),
            )
        )
    for match in _EIN_RE.finditer(text):
        # An EIN (##-#######) is format-distinct from an SSN (###-##-####),
        # so no risk of double-counting the same span between the two loops.
        spans.append(
            EntitySpan(
                entity_type=EntityType.TAX_ID,
                start=match.start(),
                end=match.end(),
                confidence=0.95,
                detector=DetectorKind.REGEX,
                raw_value=match.group(),
            )
        )
    return spans


# --------------------------------------------------------------------------
# Bank account & ABA routing numbers
# --------------------------------------------------------------------------

_ACCOUNT_LABEL_RE = re.compile(
    r"(?:account|acct)\.?\s*(?:no\.?|number|#)?\s*[:#]?\s*(\d{6,17})\b",
    re.IGNORECASE,
)
_ROUTING_LABEL_RE = re.compile(
    r"(?:routing|aba)\s*(?:no\.?|number|#)?\s*[:#]?\s*(\d{9})\b",
    re.IGNORECASE,
)
_BARE_9_DIGIT_RE = re.compile(r"\b\d{9}\b")


def _is_valid_aba_routing_number(digits: str) -> bool:
    """
    Real ABA routing-number checksum: 3·(d1+d4+d7) + 7·(d2+d5+d8) +
    1·(d3+d6+d9) must be divisible by 10. This is the same algorithm banks
    use to reject typo'd routing numbers at data entry, so it is a
    meaningful confidence signal, not decoration.
    """
    if len(digits) != 9 or not digits.isdigit():
        return False
    d = [int(c) for c in digits]
    checksum = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + 1 * (d[2] + d[5] + d[8])
    return checksum % 10 == 0


def detect_bank_account_numbers(text: str) -> list[EntitySpan]:
    spans: list[EntitySpan] = []
    for match in _ACCOUNT_LABEL_RE.finditer(text):
        digits = match.group(1)
        spans.append(
            EntitySpan(
                entity_type=EntityType.BANK_ACCOUNT,
                start=match.start(1),
                end=match.end(1),
                confidence=0.9,
                detector=DetectorKind.REGEX,
                raw_value=digits,
            )
        )
    return spans


def detect_routing_numbers(text: str) -> list[EntitySpan]:
    spans: list[EntitySpan] = []
    labeled_spans: list[tuple[int, int]] = []

    for match in _ROUTING_LABEL_RE.finditer(text):
        digits = match.group(1)
        valid = _is_valid_aba_routing_number(digits)
        labeled_spans.append((match.start(1), match.end(1)))
        spans.append(
            EntitySpan(
                entity_type=EntityType.ROUTING_NUMBER,
                start=match.start(1),
                end=match.end(1),
                confidence=0.97 if valid else 0.55,
                detector=DetectorKind.CHECKSUM_VALIDATED if valid else DetectorKind.REGEX,
                raw_value=digits,
            )
        )

    # Unlabeled bare 9-digit runs are only worth flagging if the checksum
    # actually passes -- otherwise a 9-digit account number or phone-like
    # string would drown the signal in false positives.
    for match in _BARE_9_DIGIT_RE.finditer(text):
        if any(match.start() >= s and match.end() <= e for s, e in labeled_spans):
            continue  # already captured (with a label) above
        digits = match.group()
        if _is_valid_aba_routing_number(digits):
            spans.append(
                EntitySpan(
                    entity_type=EntityType.ROUTING_NUMBER,
                    start=match.start(),
                    end=match.end(),
                    confidence=0.7,
                    detector=DetectorKind.CHECKSUM_VALIDATED,
                    raw_value=digits,
                )
            )
    return spans


# --------------------------------------------------------------------------
# Credit / debit card numbers (Luhn-validated)
# --------------------------------------------------------------------------

_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_is_valid(card_digits: str) -> bool:
    digits = [int(c) for c in card_digits]
    checksum = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def detect_card_numbers(text: str) -> list[EntitySpan]:
    spans: list[EntitySpan] = []
    for match in _CARD_CANDIDATE_RE.finditer(text):
        raw = match.group()
        digits = re.sub(r"[ -]", "", raw)
        if 13 <= len(digits) <= 19 and _luhn_is_valid(digits):
            spans.append(
                EntitySpan(
                    entity_type=EntityType.CREDIT_CARD,
                    start=match.start(),
                    end=match.end(),
                    confidence=0.96,
                    detector=DetectorKind.CHECKSUM_VALIDATED,
                    raw_value=raw,
                )
            )
    return spans


# --------------------------------------------------------------------------
# Email (bonus structured field, common on loan/tax correspondence)
# --------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def detect_emails(text: str) -> list[EntitySpan]:
    return [
        EntitySpan(
            entity_type=EntityType.EMAIL,
            start=match.start(),
            end=match.end(),
            confidence=0.99,
            detector=DetectorKind.REGEX,
            raw_value=match.group(),
        )
        for match in _EMAIL_RE.finditer(text)
    ]


#: Ordered so that, when spans overlap, engine.py's overlap-resolution can
#: reason about which detector "should" win (checksum-validated numeric
#: detectors are more specific than the bare-digit fallback within them).
ALL_REGEX_DETECTORS = (
    detect_ssn_and_tax_id,
    detect_routing_numbers,
    detect_bank_account_numbers,
    detect_card_numbers,
    detect_emails,
)
