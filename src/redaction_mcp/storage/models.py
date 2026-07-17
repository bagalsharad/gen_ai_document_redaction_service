"""Structured payloads for the secure-storage commit tool."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class RedactionAuditLogEntry(BaseModel):
    """
    The redaction audit log embedded in the metadata companion file --
    distinct from (but linked to, via `audit_entry_hash`) the process-wide
    cryptographic audit chain in `security/audit.py`.
    """

    entities_removed_count: int
    counts_by_type: dict[str, int]
    overall_confidence: float
    low_confidence_entity_count: int
    redacted_at: datetime
    operator_agent_id: str
    correlation_id: str
    audit_entry_hash: str = Field(description="Hash-chain link into the tamper-evident audit log")


class DocumentMetadata(BaseModel):
    """
    The JSON companion file written alongside the redacted document in
    object storage. This -- not the document itself -- is what downstream
    systems (data catalog, compliance dashboards, retention jobs) query
    against, so it needs to be self-describing without anyone needing to
    open the document.
    """

    document_hash_sha256: str = Field(description="SHA-256 of the redacted document, for immutability checks")
    original_hash_sha256: str = Field(description="SHA-256 of the pre-redaction document, retained for audit linkage")
    document_type: str
    line_of_business: str
    compliance_classification: str
    redaction_audit_log: RedactionAuditLogEntry
    storage_bucket: str
    storage_key: str
    committed_at: datetime


class CommitResult(BaseModel):
    """Returned by the `commit_to_secure_storage` tool."""

    storage_uri: str = Field(description="s3://bucket/key of the redacted document")
    metadata_uri: str = Field(description="s3://bucket/key of the JSON metadata companion file")
    presigned_url: str = Field(description="Short-lived, read-only URL for downstream retrieval")
    presigned_url_expires_at: datetime
    document_hash_sha256: str
    audit_entry_hash: str
