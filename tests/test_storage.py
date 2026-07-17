"""
Storage-layer tests against a real (local) Moto S3/STS/IAM server -- see
`conftest.py` for why this uses `ThreadedMotoServer` rather than the
`@mock_aws` decorator.
"""

from datetime import datetime, timezone

import pytest

from redaction_mcp.storage.models import DocumentMetadata, RedactionAuditLogEntry
from redaction_mcp.storage.s3_client import SecureStorageClient


def _sample_metadata() -> DocumentMetadata:
    return DocumentMetadata(
        document_hash_sha256="a" * 64,
        original_hash_sha256="b" * 64,
        document_type="loan_application",
        line_of_business="retail_banking",
        compliance_classification="CONFIDENTIAL-PII",
        redaction_audit_log=RedactionAuditLogEntry(
            entities_removed_count=5,
            counts_by_type={"SSN": 1, "PERSON_NAME": 2, "ADDRESS": 2},
            overall_confidence=0.82,
            low_confidence_entity_count=0,
            redacted_at=datetime.now(timezone.utc),
            operator_agent_id="redaction-mcp-server",
            correlation_id="corr-123",
            audit_entry_hash="c" * 64,
        ),
        storage_bucket="",
        storage_key="",
        committed_at=datetime.now(timezone.utc),
    )


@pytest.mark.asyncio
async def test_commit_redacted_document_uploads_file_and_metadata(storage_settings_pointed_at_moto, tmp_path):
    redacted_file = tmp_path / "redacted.txt"
    redacted_file.write_text("[REDACTED:SSN] applied for a loan.", encoding="utf-8")

    client = SecureStorageClient()
    result = await client.commit_redacted_document(
        redacted_file_path=redacted_file,
        metadata=_sample_metadata(),
    )

    assert result.storage_uri.startswith(f"s3://{storage_settings_pointed_at_moto.s3_bucket}/")
    assert result.metadata_uri.endswith(".metadata.json")
    assert result.presigned_url.startswith("http")
    assert result.document_hash_sha256 == "a" * 64

    # Verify the object and its metadata companion actually landed in the bucket.
    import aioboto3

    session = aioboto3.Session()
    async with session.client(
        "s3",
        region_name=storage_settings_pointed_at_moto.aws_region,
        endpoint_url=storage_settings_pointed_at_moto.endpoint_url,
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    ) as s3:
        key = result.storage_uri.split("/", 3)[-1]
        obj = await s3.get_object(Bucket=storage_settings_pointed_at_moto.s3_bucket, Key=key)
        body = await obj["Body"].read()
        assert body == b"[REDACTED:SSN] applied for a loan."

        metadata_key = result.metadata_uri.split("/", 3)[-1]
        meta_obj = await s3.get_object(Bucket=storage_settings_pointed_at_moto.s3_bucket, Key=metadata_key)
        meta_body = await meta_obj["Body"].read()
        assert b"redaction_audit_log" in meta_body
        assert b"CONFIDENTIAL-PII" in meta_body


@pytest.mark.asyncio
async def test_commit_rotates_credentials_via_sts_assume_role(storage_settings_pointed_at_moto, tmp_path):
    """
    Exercises the credential-rotation path: SecureStorageClient assumes an
    IAM role via STS and uses the resulting temporary credentials for the
    upload, rather than static long-lived keys.
    """
    import aioboto3

    from redaction_mcp.config import storage_settings

    session = aioboto3.Session()
    async with session.client(
        "iam",
        region_name=storage_settings_pointed_at_moto.aws_region,
        endpoint_url=storage_settings_pointed_at_moto.endpoint_url,
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    ) as iam:
        role = await iam.create_role(
            RoleName="redaction-mcp-test-role",
            AssumeRolePolicyDocument=(
                '{"Version":"2012-10-17","Statement":[{"Effect":"Allow",'
                '"Principal":{"Service":"s3.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
            ),
        )
    role_arn = role["Role"]["Arn"]

    storage_settings.sts_role_arn = role_arn
    storage_settings.sts_session_duration_seconds = 900
    try:
        redacted_file = tmp_path / "redacted.txt"
        redacted_file.write_text("[REDACTED:SSN] rotated credentials test.", encoding="utf-8")

        client = SecureStorageClient()
        result = await client.commit_redacted_document(
            redacted_file_path=redacted_file,
            metadata=_sample_metadata(),
        )
        assert result.storage_uri.startswith("s3://")
        # Confirm the rotating-credentials cache actually populated (i.e. the
        # AssumeRole call happened rather than silently falling back).
        assert client._rotating_credentials is not None
        assert client._rotating_credentials._credentials is not None
    finally:
        storage_settings.sts_role_arn = ""
