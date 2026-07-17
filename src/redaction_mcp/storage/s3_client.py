"""
Secure enterprise storage client (S3-compatible), built on `aioboto3` so
uploads, presigned-URL issuance, and STS credential rotation are all
non-blocking and can run concurrently with other documents' processing on
the same event loop.

Two governance properties this module is responsible for:

1. **Least-privilege, rotating credentials.** Rather than holding one
   long-lived IAM access key for the life of the process, the client can
   assume an IAM role via STS (`sts:AssumeRole`) and cache the resulting
   temporary credentials only until shortly before they expire, then
   transparently re-assume the role. This bounds the blast radius of a
   leaked credential to the session duration (default 15 minutes) instead
   of "until someone rotates it manually."
2. **Streamed upload.** `upload_fileobj` reads the redacted document off
   disk in bounded chunks and streams it to S3 (using boto3's underlying
   multipart transfer manager for large files) rather than loading the
   whole file into memory to build a `put_object` body.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aioboto3
from botocore.exceptions import BotoCoreError, ClientError

from redaction_mcp.config import storage_settings
from redaction_mcp.errors import StorageCredentialError, StorageUnavailableError
from redaction_mcp.storage.models import CommitResult, DocumentMetadata


class _RotatingCredentials:
    """
    Caches STS `AssumeRole` output and re-assumes the role once the cached
    credentials are within 60 seconds of expiring. A single instance is
    shared across requests so concurrent uploads reuse one set of temporary
    credentials instead of hammering STS per-document.
    """

    def __init__(self, session: aioboto3.Session, role_arn: str, session_name: str, duration_seconds: int) -> None:
        self._session = session
        self._role_arn = role_arn
        self._session_name = session_name
        self._duration_seconds = duration_seconds
        self._credentials: dict | None = None
        self._expires_at_monotonic: float = 0.0

    async def get(self) -> dict:
        if self._credentials is not None and time.monotonic() < self._expires_at_monotonic - 60:
            return self._credentials

        try:
            async with self._session.client(
                "sts", region_name=storage_settings.aws_region, endpoint_url=storage_settings.endpoint_url
            ) as sts:
                response = await sts.assume_role(
                    RoleArn=self._role_arn,
                    RoleSessionName=self._session_name,
                    DurationSeconds=self._duration_seconds,
                )
        except (ClientError, BotoCoreError) as exc:
            raise StorageCredentialError(f"STS AssumeRole failed: {exc}") from exc

        creds = response["Credentials"]
        self._credentials = {
            "aws_access_key_id": creds["AccessKeyId"],
            "aws_secret_access_key": creds["SecretAccessKey"],
            "aws_session_token": creds["SessionToken"],
        }
        self._expires_at_monotonic = time.monotonic() + self._duration_seconds
        return self._credentials


class SecureStorageClient:
    def __init__(self) -> None:
        self._session = aioboto3.Session()
        self._rotating_credentials: _RotatingCredentials | None = None
        if storage_settings.sts_role_arn:
            self._rotating_credentials = _RotatingCredentials(
                session=self._session,
                role_arn=storage_settings.sts_role_arn,
                session_name=storage_settings.sts_role_session_name,
                duration_seconds=storage_settings.sts_session_duration_seconds,
            )

    def _client_kwargs(self, credentials: dict) -> dict:
        return {
            "region_name": storage_settings.aws_region,
            "endpoint_url": storage_settings.endpoint_url,
            **credentials,
        }

    async def _get_client_kwargs(self) -> dict:
        if self._rotating_credentials is not None:
            credentials = await self._rotating_credentials.get()
            return self._client_kwargs(credentials)
        # No role configured: fall back to the default credential chain
        # (instance profile / env vars / shared config) -- appropriate for
        # local development and for deployments where the compute identity
        # itself already carries a scoped role (e.g. an ECS task role).
        return {"region_name": storage_settings.aws_region, "endpoint_url": storage_settings.endpoint_url}

    def _build_object_key(self, document_type: str, redacted_sha256: str) -> str:
        now = datetime.now(timezone.utc)
        safe_doc_type = document_type.strip().lower().replace(" ", "_") or "unclassified"
        return (
            f"{storage_settings.key_prefix.rstrip('/')}/{safe_doc_type}/"
            f"{now:%Y/%m/%d}/{redacted_sha256}.txt"
        )

    async def commit_redacted_document(
        self,
        *,
        redacted_file_path: Path,
        metadata: DocumentMetadata,
    ) -> CommitResult:
        """
        Upload the redacted document and its JSON metadata companion, then
        issue a short-lived presigned URL for downstream retrieval.
        """
        object_key = self._build_object_key(metadata.document_type, metadata.document_hash_sha256)
        metadata_key = f"{object_key}.metadata.json"

        metadata.storage_bucket = storage_settings.s3_bucket
        metadata.storage_key = object_key

        client_kwargs = await self._get_client_kwargs()

        try:
            async with self._session.client("s3", **client_kwargs) as s3:
                # Streamed upload: boto3's transfer manager reads the file
                # in bounded chunks (and transparently multiparts large
                # files) rather than requiring the whole document in memory.
                with redacted_file_path.open("rb") as fileobj:
                    await s3.upload_fileobj(
                        fileobj,
                        storage_settings.s3_bucket,
                        object_key,
                        ExtraArgs={
                            "ServerSideEncryption": "aws:kms",
                            "Metadata": {
                                "document-type": metadata.document_type,
                                "line-of-business": metadata.line_of_business,
                                "compliance-classification": metadata.compliance_classification,
                                "sha256": metadata.document_hash_sha256,
                            },
                        },
                    )

                await s3.put_object(
                    Bucket=storage_settings.s3_bucket,
                    Key=metadata_key,
                    Body=metadata.model_dump_json(indent=2).encode("utf-8"),
                    ContentType="application/json",
                    ServerSideEncryption="aws:kms",
                )

                presigned_url = await s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": storage_settings.s3_bucket, "Key": object_key},
                    ExpiresIn=storage_settings.presigned_url_ttl_seconds,
                )
        except (ClientError, BotoCoreError) as exc:
            raise StorageUnavailableError(f"Failed to commit document to secure storage: {exc}") from exc

        expires_at = datetime.now(timezone.utc) + timedelta(seconds=storage_settings.presigned_url_ttl_seconds)

        return CommitResult(
            storage_uri=f"s3://{storage_settings.s3_bucket}/{object_key}",
            metadata_uri=f"s3://{storage_settings.s3_bucket}/{metadata_key}",
            presigned_url=presigned_url,
            presigned_url_expires_at=expires_at,
            document_hash_sha256=metadata.document_hash_sha256,
            audit_entry_hash=metadata.redaction_audit_log.audit_entry_hash,
        )
