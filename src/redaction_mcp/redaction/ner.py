"""
Mock Named-Entity-Recognition pipeline for unstructured PII: client names and
addresses.

Regex is the right tool for SSNs and routing numbers because those fields
have a fixed grammar. Names and addresses don't -- "Jonathan Q. Whitfield
III" and "1600 Amphitheatre Pkwy, Mountain View, CA 94043" have no shared
character-class structure a single regex can capture reliably. Real systems
solve this with a trained sequence-labeling model (spaCy's
`en_core_web_trf`, AWS Comprehend PII, or Presidio's `AnalyzerEngine`, which
wraps spaCy with a curated recognizer registry).

This module is a **mock** stand-in for that model: a label-anchored
heuristic recognizer that mimics an NER pipeline's *interface* --
`detect(text) -> list[EntitySpan]` with a confidence score per span -- so
`RedactionEngine` is completely decoupled from which recognizer implements
it. Swapping in Presidio/spaCy later is a one-class change: implement
`NERPipeline.detect` and pass the new instance into `RedactionEngine`;
nothing else in this codebase needs to know the difference.
"""

from __future__ import annotations

import re
from typing import Protocol

from redaction_mcp.redaction.models import DetectorKind, EntityType
from redaction_mcp.redaction.spans import EntitySpan


class NERPipeline(Protocol):
    """Structural interface every named-entity recognizer must satisfy."""

    def detect(self, text: str) -> list[EntitySpan]: ...


# A name token is a capitalized word (allows hyphenation and apostrophes:
# "Anne-Marie", "O'Brien") or a small set of generational/professional
# suffixes ("Jr.", "III").
_NAME_TOKEN = r"[A-Z][a-zA-Z'\-]*\.?"
_NAME_SEQUENCE = rf"(?:{_NAME_TOKEN}\s+){{1,3}}{_NAME_TOKEN}"

# Labels that precede a person's name on financial-services forms.
_PERSON_LABEL_RE = re.compile(
    rf"(?:applicant|borrower|co-borrower|client|account holder|policyholder|"
    rf"employee|beneficiary)\s*(?:name)?\s*[:#]\s*({_NAME_SEQUENCE})",
    re.IGNORECASE,
)

# Honorific-anchored names carry a bit less certainty than a labeled field
# (an honorific can appear in prose that isn't a PII field, e.g. "Dr. Smith
# published a paper"), so this pattern is scored lower than the label match.
_HONORIFIC_RE = re.compile(rf"\b(?:Mr|Mrs|Ms|Dr|Prof)\.\s+({_NAME_SEQUENCE})")

_US_STATE_ABBR = (
    "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|"
    "NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
)
_STREET_SUFFIX = (
    r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Lane|Ln|Drive|Dr|Court|Ct|"
    r"Way|Place|Pl|Terrace|Ter|Circle|Cir|Highway|Hwy)"
)

# A full postal address: "123 Main St, Springfield, IL 62704" (optional
# unit/apt). Confident enough to stand alone without a preceding label.
_FULL_ADDRESS_RE = re.compile(
    rf"\b\d{{1,6}}\s+[A-Za-z0-9.'\- ]+?\s+{_STREET_SUFFIX}\.?"
    rf"(?:,?\s+(?:Apt|Suite|Ste|Unit)\.?\s*[\w-]+)?"
    rf",?\s+[A-Za-z .'\-]+,\s+(?:{_US_STATE_ABBR})\s+\d{{5}}(?:-\d{{4}})?\b"
)

_ADDRESS_LABEL_RE = re.compile(
    r"(?:mailing\s+address|property\s+address|address)\s*[:#]\s*([^\n]{10,120})",
    re.IGNORECASE,
)


class MockNERPipeline:
    """
    Heuristic, dependency-free recognizer for PERSON_NAME and ADDRESS spans.

    Confidence policy:
      * A name/address preceded by an explicit form label ("Applicant Name:")
        is high confidence (0.92) -- the surrounding structure all but
        guarantees the field's semantics.
      * A honorific-anchored name ("Dr. Maria Chen") is medium confidence
        (0.65) -- honorifics are a strong but not certain PII signal.
      * A full, unlabeled postal address matching US mail-format conventions
        is medium-high confidence (0.8) -- the format is quite distinctive
        but could rarely appear in boilerplate/legal text.
    """

    def detect(self, text: str) -> list[EntitySpan]:
        spans: list[EntitySpan] = []
        spans.extend(self._detect_names(text))
        spans.extend(self._detect_addresses(text))
        return spans

    def _detect_names(self, text: str) -> list[EntitySpan]:
        spans: list[EntitySpan] = []
        for match in _PERSON_LABEL_RE.finditer(text):
            spans.append(
                EntitySpan(
                    entity_type=EntityType.PERSON_NAME,
                    start=match.start(1),
                    end=match.end(1),
                    confidence=0.92,
                    detector=DetectorKind.MOCK_NER,
                    raw_value=match.group(1),
                )
            )
        labeled_ranges = [(s.start, s.end) for s in spans]
        for match in _HONORIFIC_RE.finditer(text):
            if any(match.start(1) >= s and match.end(1) <= e for s, e in labeled_ranges):
                continue
            spans.append(
                EntitySpan(
                    entity_type=EntityType.PERSON_NAME,
                    start=match.start(1),
                    end=match.end(1),
                    confidence=0.65,
                    detector=DetectorKind.MOCK_NER,
                    raw_value=match.group(1),
                )
            )
        return spans

    def _detect_addresses(self, text: str) -> list[EntitySpan]:
        spans: list[EntitySpan] = []
        matched_ranges: list[tuple[int, int]] = []

        for match in _ADDRESS_LABEL_RE.finditer(text):
            value = match.group(1).strip()
            start = match.start(1) + (len(match.group(1)) - len(match.group(1).lstrip()))
            spans.append(
                EntitySpan(
                    entity_type=EntityType.ADDRESS,
                    start=start,
                    end=start + len(value),
                    confidence=0.9,
                    detector=DetectorKind.MOCK_NER,
                    raw_value=value,
                )
            )
            matched_ranges.append((start, start + len(value)))

        for match in _FULL_ADDRESS_RE.finditer(text):
            if any(match.start() >= s and match.end() <= e for s, e in matched_ranges):
                continue
            spans.append(
                EntitySpan(
                    entity_type=EntityType.ADDRESS,
                    start=match.start(),
                    end=match.end(),
                    confidence=0.8,
                    detector=DetectorKind.MOCK_NER,
                    raw_value=match.group(),
                )
            )
        return spans
