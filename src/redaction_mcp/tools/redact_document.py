"""
`redact_document` -- phase one of the two-phase redaction workflow.

This tool is the **verification** half of the split described in the
top-level README: it streams a document through the hybrid redaction
engine, writes the redacted output to scratch disk, and returns a
`RedactionSummary` the calling agent can inspect (entity counts, confidence
scores, masked previews) *before* anything is written to durable enterprise
storage. Nothing here is a write to S3 -- that only happens if the agent (or
a human reviewer it defers to) subsequently calls `commit_to_secure_storage`
with the `redaction_id` this tool returns.

Least-privilege note: the dict this function returns is the *entire*
surface area the calling LLM ever sees for this document. It contains
entity types, offsets, confidence scores, and masked previews (e.g.
`***-**-1234`) -- never the raw document text and never an unredacted PII
value. See `redaction/spans.py::EntitySpan.masked_preview` for the masking
rules that make this guarantee mechanical rather than a matter of prompting
discipline.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from mcp.server.fastmcp import Context

from redaction_mcp.app_context import AppContext
from redaction_mcp.config import redaction_settings
from redaction_mcp.errors import DocumentNotFoundError, RedactionMCPError
from redaction_mcp.logging_config import bind_request_context
from redaction_mcp.redaction.engine import RedactionEngine
from redaction_mcp.security.audit import record_audit_event, stopwatch
from redaction_mcp.security.crypto import LocalKeyProvider, StreamCipher
from redaction_mcp.security.scratch import new_session_scratch_dir, secure_delete_file
from redaction_mcp.tools.session import PendingRedaction

logger = logging.getLogger(__name__)


async def redact_document(
    ctx: Context,
    source_path: str,
    document_type: str,
    line_of_business: str,
    is_encrypted: bool = False,
    encryption_key_ref: str = "default",
    correlation_id: str | None = None,
    user_principal: str = "unknown-agent",
) -> dict:
    """
    Stream-redact a document and return a structural preview for human/agent
    verification. Does not write anything to enterprise storage.

    Args:
        source_path: Absolute path to the source document on a volume this
            server can read (e.g. a secure ingestion drop zone). Never a
            base64 blob in the tool call -- keeping large content out of the
            MCP transport is what makes true streaming possible.
        document_type: e.g. "loan_application", "tax_form_1040",
            "trade_confirmation". Used for storage categorization if later
            committed.
        line_of_business: e.g. "retail_banking", "wealth_management".
        is_encrypted: If true, `source_path` is decrypted (via the
            envelope-encryption simulation in `security/crypto.py`) onto
            scratch disk before redaction, and that decrypted scratch copy
            is securely wiped immediately after this call -- regardless of
            success or failure.
        encryption_key_ref: Opaque reference the configured `KeyProvider`
            resolves to a data key. Ignored if `is_encrypted` is false.
        correlation_id: Propagated end-to-end through logs/audit; generated
            if not supplied by the caller.
        user_principal: Identity of the human or agent on whose behalf this
            call is being made (distinct from the service's own operator
            identity, which is recorded separately on the audit entry).

    Returns:
        A dict shaped like `redaction.models.RedactionSummary`, plus
        `audit_entry_hash` and `correlation_id`.
    """
    correlation_id = correlation_id or str(uuid.uuid4())
    bind_request_context(correlation_id, user_principal)
    app_ctx: AppContext = ctx.request_context.lifespan_context

    source = Path(source_path)
    session_dir = new_session_scratch_dir()
    redaction_id = session_dir.name
    plaintext_source = source

    with stopwatch() as sw:
        try:
            if not source.exists():
                raise DocumentNotFoundError(f"Source document not found: {source_path}")

            if is_encrypted:
                key_provider = LocalKeyProvider(redaction_settings.local_data_key_b64)
                data_key = await key_provider.get_data_key(encryption_key_ref)
                cipher = StreamCipher(data_key)
                decrypted_path = session_dir / "decrypted_source.txt"
                await cipher.decrypt_file(source, decrypted_path)
                plaintext_source = decrypted_path

            redacted_path = session_dir / "redacted_output.txt"
            engine = RedactionEngine()
            summary = await engine.redact_stream(
                plaintext_source,
                redacted_path,
                redaction_id=redaction_id,
                document_type=document_type,
                line_of_business=line_of_business,
            )
        except RedactionMCPError as exc:
            await record_audit_event(
                event="document_redaction_failed",
                original_file_hash="unavailable",
                redacted_file_hash=None,
                execution_time_ms=sw.elapsed_ms(),
                error_code=exc.code,
                error_message=str(exc),
                redaction_id=redaction_id,
            )
            await _cleanup_failed_session(session_dir, plaintext_source, source)
            return {
                "success": False,
                "error": {"code": exc.code, "message": str(exc)},
                "correlation_id": correlation_id,
                "redaction_id": None,
            }
        finally:
            # Zero-trust cleanup: the decrypted, unredacted scratch copy must
            # never outlive this single call, success or failure. The
            # *redacted* output (no PII left in it) is deliberately kept --
            # it is what commit_to_secure_storage will later upload.
            if plaintext_source != source and plaintext_source.exists():
                await secure_delete_file(plaintext_source)

        pending = PendingRedaction(
            redaction_id=redaction_id,
            scratch_dir=session_dir,
            redacted_file_path=redacted_path,
            summary=summary,
            correlation_id=correlation_id,
            user_principal=user_principal,
            created_at_monotonic=time.monotonic(),
        )
        await app_ctx.session_registry.put(pending)

        entry_hash = await record_audit_event(
            event="document_redacted",
            original_file_hash=summary.original_sha256,
            redacted_file_hash=summary.redacted_sha256,
            execution_time_ms=sw.elapsed_ms(),
            pii_entity_counts=summary.counts_by_type,
            redaction_id=redaction_id,
        )

    result = summary.model_dump(mode="json")
    result.update(
        {
            "success": True,
            "audit_entry_hash": entry_hash,
            "correlation_id": correlation_id,
            "requires_human_review": summary.low_confidence_entity_count > 0,
        }
    )
    return result


async def _cleanup_failed_session(session_dir: Path, plaintext_source: Path, original_source: Path) -> None:
    """Best-effort scratch cleanup when redaction fails partway through."""
    if plaintext_source != original_source and plaintext_source.exists():
        await secure_delete_file(plaintext_source)
    if session_dir.exists():
        for child in session_dir.iterdir():
            if child.is_file():
                await secure_delete_file(child)
        try:
            session_dir.rmdir()
        except OSError:
            logger.warning("failed_session_scratch_dir_not_empty", extra={"path": str(session_dir)})
