"""
Centralized configuration for the redaction MCP server.

All tunables are environment-driven (12-factor style) so the same container
image can move between dev / staging / prod without a rebuild, and so secrets
(role ARNs, bucket names) never get hardcoded into source that ends up in git
history.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RedactionSettings(BaseSettings):
    """Tunables for the local redaction engine and scratch-disk handling."""

    model_config = SettingsConfigDict(env_prefix="REDACTION_", env_file=".env", extra="ignore")

    scratch_dir: Path = Field(default=Path("/tmp/redaction-mcp/scratch"))
    chunk_size_bytes: int = Field(default=64 * 1024, description="Streaming read chunk size")
    overlap_chars: int = Field(
        default=256,
        description=(
            "Characters carried over between chunks so a PII pattern that straddles a "
            "chunk boundary is never truncated mid-match."
        ),
    )
    low_confidence_threshold: float = Field(
        default=0.75,
        description="Entities detected below this confidence are surfaced for human review.",
    )
    session_ttl_seconds: int = Field(
        default=1800,
        description="How long a redaction_id (pending commit) survives before scratch is wiped.",
    )
    local_data_key_b64: str = Field(
        default="",
        description=(
            "Base64 32-byte key used by the local envelope-encryption simulation "
            "(stand-in for an AWS KMS data key) when decrypting inbound documents."
        ),
    )


class StorageSettings(BaseSettings):
    """Tunables for the secure enterprise storage (S3-compatible) integration."""

    model_config = SettingsConfigDict(env_prefix="STORAGE_", env_file=".env", extra="ignore")

    s3_bucket: str = Field(default="bank-redacted-documents")
    aws_region: str = Field(default="us-east-1")
    presigned_url_ttl_seconds: int = Field(default=900, description="15 minutes, short-lived by default")
    key_prefix: str = Field(default="redacted/")
    endpoint_url: str | None = Field(
        default=None,
        description="Override for the S3/STS endpoint -- used in tests against a local Moto server; unset in prod.",
    )

    sts_role_arn: str = Field(
        default="",
        description="If set, the storage client assumes this role for short-lived, rotating credentials.",
    )
    sts_session_duration_seconds: int = Field(default=900)
    sts_role_session_name: str = Field(default="redaction-mcp")


class GovernanceSettings(BaseSettings):
    """Cross-cutting audit / compliance metadata."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    default_compliance_classification: str = Field(default="CONFIDENTIAL-PII")
    service_principal_id: str = Field(
        default="redaction-mcp-server",
        description="Operator/agent identity recorded on every audit log entry for this service.",
    )


redaction_settings = RedactionSettings()
storage_settings = StorageSettings()
governance_settings = GovernanceSettings()
