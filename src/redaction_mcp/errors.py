"""
Typed error boundary for the redaction MCP server.

Every tool entrypoint catches exactly these types (never a bare `Exception`
that could swallow a bug) and converts them into a structured MCP tool error
result -- see tools/redact_document.py and tools/commit_to_secure_storage.py.
Keeping the taxonomy narrow forces every new failure mode to be classified
deliberately rather than falling through to a generic 500-style message.
"""

from __future__ import annotations


class RedactionMCPError(Exception):
    """Base class for all errors raised inside this service."""

    #: Machine-readable code returned to the calling agent. Stable across
    #: releases so client-side retry/branching logic doesn't have to parse
    #: prose error strings.
    code: str = "internal_error"


class DocumentNotFoundError(RedactionMCPError):
    code = "document_not_found"


class DocumentCorruptedError(RedactionMCPError):
    """Raised when the source document cannot be decrypted or decoded."""

    code = "document_corrupted"


class RedactionSessionExpiredError(RedactionMCPError):
    """
    Raised when `commit_to_secure_storage` references a `redaction_id` whose
    scratch files have already been securely wiped (TTL exceeded, or the
    session was already committed once).
    """

    code = "redaction_session_expired"


class RedactionIntegrityError(RedactionMCPError):
    """
    Raised when a post-redaction verification check fails -- e.g. the
    redacted file's hash doesn't match what was recorded when the redaction
    preview was generated, meaning the scratch file was mutated between the
    two tool calls.
    """

    code = "redaction_integrity_error"


class StorageUnavailableError(RedactionMCPError):
    """Raised when the S3-compatible backend is unreachable or throttling."""

    code = "storage_unavailable"


class StorageCredentialError(RedactionMCPError):
    """Raised when STS AssumeRole / credential rotation fails."""

    code = "storage_credential_error"
