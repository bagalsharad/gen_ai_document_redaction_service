"""
Structured data contracts for the redaction pipeline.

These models are the "verification loop" payload: everything a calling agent
sees about a document's PII comes through `RedactionSummary`, and it is
deliberately shaped so the *unredacted content never appears in it* -- only
entity types, offsets, confidence scores, and a masked preview (e.g.
`***-**-1234`). See the architecture notes in the top-level README for why
this boundary is load-bearing, not incidental.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    SSN = "SSN"
    TAX_ID = "TAX_ID"
    BANK_ACCOUNT = "BANK_ACCOUNT"
    ROUTING_NUMBER = "ROUTING_NUMBER"
    CREDIT_CARD = "CREDIT_CARD"
    EMAIL = "EMAIL"
    PERSON_NAME = "PERSON_NAME"
    ADDRESS = "ADDRESS"


class DetectorKind(str, Enum):
    """Which stage of the hybrid engine produced a given entity."""

    REGEX = "regex"
    CHECKSUM_VALIDATED = "checksum_validated"  # regex + Luhn/ABA validation
    MOCK_NER = "mock_ner"


class RedactedEntity(BaseModel):
    """
    One detected-and-masked PII span.

    `masked_preview` intentionally never carries enough of the original
    value to reconstruct it (see `redaction.engine.mask_value`) -- it exists
    purely so a human or an agent reviewing the summary can sanity-check
    *which* piece of text was caught without the raw value ever leaving the
    redaction engine's process memory.
    """

    entity_type: EntityType
    start_offset: int = Field(ge=0, description="Character offset in the original document")
    end_offset: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    detector: DetectorKind
    masked_preview: str


class RedactionSummary(BaseModel):
    """
    Returned by the `redact_document` tool. This is the full "verification
    loop" contract the parent agent inspects before deciding whether to call
    `commit_to_secure_storage`.
    """

    redaction_id: str = Field(description="Opaque handle for the pending, uncommitted redacted file")
    entities: list[RedactedEntity]
    counts_by_type: dict[EntityType, int]
    total_entities: int
    overall_confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Minimum confidence across all detected entities -- the weakest link, not the average.",
    )
    low_confidence_entity_count: int = Field(
        description="Entities below REDACTION_LOW_CONFIDENCE_THRESHOLD; a nonzero count should gate human review."
    )
    original_sha256: str
    redacted_sha256: str
    bytes_processed: int
    document_type: str
    line_of_business: str
