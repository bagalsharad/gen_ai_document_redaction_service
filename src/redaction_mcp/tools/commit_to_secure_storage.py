"""
`commit_to_secure_storage` -- phase two of the two-phase redaction workflow.

This tool is deliberately the *only* place in the service that performs a
write to durable enterprise storage, and it only ever operates on a
`redaction_id` produced by a prior `redact_document` call -- there is no
path for a document to reach S3 without having gone through the verification
step first. See the top-level README for the full rationale
(human-in-the-loop gating, least privilege) behind keeping these as two
tools instead of one.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from mcp.server.fastmcp import Context

from redaction_mcp.app_context import AppContext
from redaction_mcp.config import governance_settings
from redaction_mcp.errors import (
    RedactionIntegrityError,
    RedactionMCPError,
    RedactionSessionExpiredError,
    StorageCredentialError,
    StorageUnavailableError,
)
from redaction_mcp.logging_config import bind_request_context
from redaction_mcp.security.audit import record_audit_event, stopwatch
from redaction_mcp.security.hashing import sha256_file_streaming
from redaction_mcp.security.scratch import secure_delete_tree
from redaction_mcp.storage.models import DocumentMetadata, RedactionAuditLogEntry

logger = logging.getLogger(__name__)


async def commit_to_secure_storage(
    ctx: Context,
    redaction_id: str,
    approved_by: str,
    compliance_classification: str | None = None,
) -> dict:
    """
    Upload the previously-redacted document (referenced by `redaction_id`)
    and its structured metadata companion to enterprise storage, then wipe
    the local scratch copy.

    Args:
        redaction_id: Handle returned by a prior `redact_document` call.
            Single-use -- once committed (or once its TTL expires) it can't
            be reused.
        approved_by: Identity of the human or agent policy that authorized
            this write. Recorded on the audit entry; this tool does not
            itself enforce an approval workflow -- that decision belongs to
            the calling agent / human-in-the-loop UI, which is precisely why
            this step is a separate tool call the caller can choose not to
            make.
        compliance_classification: Overrides the service default (e.g.
            "CONFIDENTIAL-PII", "RESTRICTED-TAX") if this document warrants
            stricter handling.

    Returns:
        A dict shaped like `storage.models.CommitResult` on success, or a
        `{"success": False, "error": {...}}` payload the calling agent can
        branch on (transient storage failures leave the session intact so a
        retry doesn't require re-redacting; integrity failures do not).
    """
    app_ctx: AppContext = ctx.request_context.lifespan_context

    try:
        pending = await app_ctx.session_registry.pop_active(redaction_id)
    except RedactionSessionExpiredError as exc:
        return {
            "success": False,
            "error": {"code": exc.code, "message": str(exc)},
            "redaction_id": redaction_id,
        }

    bind_request_context(pending.correlation_id, pending.user_principal)

    with stopwatch() as sw:
        try:
            # Integrity re-check: the redacted scratch file must still hash
            # to what the preview summary recorded. This guards against the
            # (unlikely, but not impossible in a shared scratch volume)
            # scenario where the file was mutated between the two tool
            # calls -- we refuse to silently commit something that no longer
            # matches what was reviewed.
            current_hash = await sha256_file_streaming(pending.redacted_file_path)
            if current_hash != pending.summary.redacted_sha256:
                raise RedactionIntegrityError(
                    f"redaction_id={redaction_id} redacted file hash changed since review "
                    f"(expected {pending.summary.redacted_sha256}, found {current_hash}); refusing to commit."
                )

            entry_hash = await record_audit_event(
                event="document_committed_to_storage",
                original_file_hash=pending.summary.original_sha256,
                redacted_file_hash=pending.summary.redacted_sha256,
                execution_time_ms=sw.elapsed_ms(),
                compliance_classification=compliance_classification,
                pii_entity_counts=pending.summary.counts_by_type,
                redaction_id=redaction_id,
                approved_by=approved_by,
            )

            audit_log_entry = RedactionAuditLogEntry(
                entities_removed_count=pending.summary.total_entities,
                counts_by_type=pending.summary.counts_by_type,
                overall_confidence=pending.summary.overall_confidence,
                low_confidence_entity_count=pending.summary.low_confidence_entity_count,
                redacted_at=datetime.now(timezone.utc),
                operator_agent_id=governance_settings.service_principal_id,
                correlation_id=pending.correlation_id,
                audit_entry_hash=entry_hash,
            )

            metadata = DocumentMetadata(
                document_hash_sha256=pending.summary.redacted_sha256,
                original_hash_sha256=pending.summary.original_sha256,
                document_type=pending.summary.document_type,
                line_of_business=pending.summary.line_of_business,
                compliance_classification=(
                    compliance_classification or governance_settings.default_compliance_classification
                ),
                redaction_audit_log=audit_log_entry,
                storage_bucket="",  # populated by the storage client once the key is built
                storage_key="",
                committed_at=datetime.now(timezone.utc),
            )

            commit_result = await app_ctx.storage_client.commit_redacted_document(
                redacted_file_path=pending.redacted_file_path,
                metadata=metadata,
            )

        except RedactionIntegrityError as exc:
            # The document no longer matches what was reviewed -- do not
            # allow a retry against this redaction_id; force a fresh
            # redact_document call so the agent reviews the *current* state
            # of the file, and wipe the now-suspect scratch copy.
            await record_audit_event(
                event="document_commit_integrity_failure",
                original_file_hash=pending.summary.original_sha256,
                redacted_file_hash=pending.summary.redacted_sha256,
                execution_time_ms=sw.elapsed_ms(),
                error_code=exc.code,
                error_message=str(exc),
                redaction_id=redaction_id,
            )
            await secure_delete_tree(pending.scratch_dir)
            return {
                "success": False,
                "error": {"code": exc.code, "message": str(exc)},
                "correlation_id": pending.correlation_id,
                "retryable": False,
            }

        except (StorageUnavailableError, StorageCredentialError) as exc:
            # Transient/external failure -- the document itself is fine, the
            # storage backend or its credentials are the problem. Restore
            # the session so the agent can retry the commit without paying
            # to re-run redaction (and without asking a human to re-review
            # a preview that hasn't changed).
            await record_audit_event(
                event="document_commit_failed",
                original_file_hash=pending.summary.original_sha256,
                redacted_file_hash=pending.summary.redacted_sha256,
                execution_time_ms=sw.elapsed_ms(),
                error_code=exc.code,
                error_message=str(exc),
                redaction_id=redaction_id,
            )
            await app_ctx.session_registry.put(pending)
            return {
                "success": False,
                "error": {"code": exc.code, "message": str(exc)},
                "correlation_id": pending.correlation_id,
                "retryable": True,
            }

        except RedactionMCPError as exc:  # pragma: no cover - defensive catch-all for the taxonomy
            await record_audit_event(
                event="document_commit_failed",
                original_file_hash=pending.summary.original_sha256,
                redacted_file_hash=pending.summary.redacted_sha256,
                execution_time_ms=sw.elapsed_ms(),
                error_code=exc.code,
                error_message=str(exc),
                redaction_id=redaction_id,
            )
            await app_ctx.session_registry.put(pending)
            return {
                "success": False,
                "error": {"code": exc.code, "message": str(exc)},
                "correlation_id": pending.correlation_id,
                "retryable": True,
            }

        else:
            # Durably persisted -- the local scratch copy is now a redundant,
            # ungoverned second replica of a governed document; wipe it.
            await secure_delete_tree(pending.scratch_dir)

    result = commit_result.model_dump(mode="json")
    result.update({"success": True, "correlation_id": pending.correlation_id})
    return result
