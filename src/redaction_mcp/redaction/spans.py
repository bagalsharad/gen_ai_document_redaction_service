"""
Internal (process-local, never serialized) representation of a detected PII
span, plus the masking rules that turn a raw value into both (a) the
replacement token written into the redacted document and (b) the safe
preview surfaced to the calling agent.

`EntitySpan.raw_value` is the one place in this codebase that ever holds an
unredacted PII value in a Python object. It is consumed synchronously inside
`redaction.engine` to build the masked replacement and preview strings, and
is never logged, never put on `RedactedEntity` (the Pydantic model that
crosses the MCP tool boundary), and never retained after the chunk that
produced it has been redacted and flushed to disk.
"""

from __future__ import annotations

from dataclasses import dataclass

from redaction_mcp.redaction.models import DetectorKind, EntityType

# Entity types where showing a truncated real fragment (last 4 digits) is
# both industry-standard practice (statements/receipts do this everywhere)
# and low-risk in isolation. Everything else masks to the bare entity type
# with zero characters of the original value retained.
_PARTIAL_REVEAL_TYPES = frozenset(
    {
        EntityType.SSN,
        EntityType.BANK_ACCOUNT,
        EntityType.ROUTING_NUMBER,
        EntityType.CREDIT_CARD,
    }
)


@dataclass(frozen=True, slots=True)
class EntitySpan:
    entity_type: EntityType
    start: int
    end: int
    confidence: float
    detector: DetectorKind
    raw_value: str

    def replacement_token(self) -> str:
        """The string written into the redacted output in place of raw_value."""
        return f"[REDACTED:{self.entity_type.value}]"

    def masked_preview(self) -> str:
        """
        Safe-for-agent-context preview. Digits-only entities keep at most the
        last 4 characters (e.g. `***-**-1234`); everything else -- names,
        addresses, emails -- reveals nothing but its type, because there is
        no "last 4 digits" equivalent that is actually safe for free text.
        """
        if self.entity_type not in _PARTIAL_REVEAL_TYPES:
            return f"[{self.entity_type.value}]"

        digits = [c for c in self.raw_value if c.isdigit()]
        if len(digits) <= 4:
            return f"[{self.entity_type.value}:***]"
        last_four = "".join(digits[-4:])
        return f"[{self.entity_type.value}:***{last_four}]"

    def overlaps(self, other: "EntitySpan") -> bool:
        return self.start < other.end and other.start < self.end
