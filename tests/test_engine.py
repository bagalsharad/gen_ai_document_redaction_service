"""
Integration-style tests for the streaming redaction engine itself (not the
MCP tool wrapper). These exercise the actual chunked file I/O path, not just
the in-memory detector functions, since the chunk-boundary handling is the
part of this system most likely to hide a subtle bug.
"""

from pathlib import Path

import pytest

from redaction_mcp.redaction.engine import RedactionEngine

SAMPLE_DOC = Path(__file__).parent.parent / "examples" / "sample_loan_application.txt"


@pytest.mark.asyncio
async def test_redact_stream_end_to_end(tmp_path):
    dest = tmp_path / "redacted.txt"
    engine = RedactionEngine()

    summary = await engine.redact_stream(
        SAMPLE_DOC,
        dest,
        redaction_id="test-session-1",
        document_type="loan_application",
        line_of_business="retail_banking",
    )

    redacted_text = dest.read_text(encoding="utf-8")

    # No raw PII should survive into the redacted output.
    assert "512-33-8890" not in redacted_text
    assert "84-1923456" not in redacted_text
    assert "00293841127" not in redacted_text
    assert "026009593" not in redacted_text
    assert "4111 1111 1111 1111" not in redacted_text
    assert "jonathan.whitfield@example-mail.com" not in redacted_text
    assert "Whitfield" not in redacted_text
    assert "Springfield" not in redacted_text

    # Every entity type the sample document exercises should be represented.
    found_types = set(summary.counts_by_type)
    assert {"SSN", "TAX_ID", "BANK_ACCOUNT", "ROUTING_NUMBER", "CREDIT_CARD", "EMAIL", "PERSON_NAME", "ADDRESS"} <= found_types

    # The verification-loop contract: previews reveal at most a truncated
    # fragment, never the full raw value.
    for entity in summary.entities:
        assert entity.masked_preview.startswith("[")
        assert "Whitfield" not in entity.masked_preview
        assert "512-33-8890" not in entity.masked_preview

    assert summary.original_sha256 != summary.redacted_sha256
    assert summary.bytes_processed > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("ssn_start_offset", [0, 3, 9, 17, 40])
async def test_chunk_boundary_never_splits_a_match(tmp_path, ssn_start_offset):
    """
    Use a chunk size *smaller than the SSN pattern itself* (11 characters),
    parametrized across several offsets, so across this parametrization the
    SSN is guaranteed to straddle at least one raw `fin.read()` boundary in
    a way no single physical chunk could ever contain it whole. If
    `_scan_and_flush`'s cutoff-adjustment ever regressed to redacting only
    the just-flushed slice instead of the full accumulated buffer, this is
    exactly the case that would silently leak the SSN into the output.
    """
    source = tmp_path / "source.txt"
    ssn = "512-33-8890"
    padding_a = "A" * ssn_start_offset + (" " if ssn_start_offset else "")
    padding_b = " " + "B" * 61
    text = padding_a + ssn + padding_b
    source.write_text(text, encoding="utf-8")

    dest = tmp_path / "redacted.txt"
    # Chunk size (5) < len(ssn) (11): no single raw chunk read can ever
    # contain the whole pattern, so this only passes if the overlap/carry
    # mechanism is genuinely reassembling the full buffer each round.
    engine = RedactionEngine(chunk_size_bytes=5, overlap_chars=12)

    summary = await engine.redact_stream(
        source,
        dest,
        redaction_id="boundary-test",
        document_type="test",
        line_of_business="test",
    )

    redacted_text = dest.read_text(encoding="utf-8")
    assert ssn not in redacted_text
    assert "[REDACTED:SSN]" in redacted_text
    assert summary.counts_by_type.get("SSN") == 1
    # Everything outside the SSN itself must be preserved byte-for-byte.
    assert redacted_text == padding_a + "[REDACTED:SSN]" + padding_b


@pytest.mark.asyncio
async def test_low_confidence_entities_are_flagged(tmp_path):
    source = tmp_path / "source.txt"
    # An unlabeled routing-number-shaped digit run with a bad checksum
    # should not appear at all; a labeled one with a bad checksum should be
    # flagged, but at low confidence.
    source.write_text("Routing Number: 123456789", encoding="utf-8")
    dest = tmp_path / "redacted.txt"

    engine = RedactionEngine(low_confidence_threshold=0.75)
    summary = await engine.redact_stream(
        source, dest, redaction_id="low-conf", document_type="test", line_of_business="test"
    )

    assert summary.low_confidence_entity_count == 1
    assert summary.overall_confidence < 0.75
