"""
Shared pytest fixtures.

Storage tests run against a real `moto` server (`ThreadedMotoServer`) bound
to `endpoint_url`, rather than the `@mock_aws` decorator -- `aioboto3`'s
aiohttp-based transport isn't compatible with moto's decorator-level patch
of the synchronous botocore HTTP stack (streamed response bodies come back
as plain `bytes` instead of something the aiohttp-based client can `await`).
Pointing the client at a real (local, ephemeral) HTTP server sidesteps that
mismatch entirely and is the pattern moto's own docs recommend for async
SDKs.
"""

from __future__ import annotations

import os

import pytest
import pytest_asyncio

os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")
os.environ.setdefault("AWS_SECURITY_TOKEN", "testing")
os.environ.setdefault("AWS_SESSION_TOKEN", "testing")


@pytest.fixture(scope="session")
def moto_server():
    from moto.server import ThreadedMotoServer

    server = ThreadedMotoServer(port=0)
    server.start()
    host, port = server.get_host_and_port()
    yield f"http://{host}:{port}"
    server.stop()


@pytest_asyncio.fixture
async def storage_settings_pointed_at_moto(moto_server, tmp_path):
    from redaction_mcp.config import storage_settings

    original_endpoint = storage_settings.endpoint_url
    original_bucket = storage_settings.s3_bucket
    storage_settings.endpoint_url = moto_server
    storage_settings.s3_bucket = "test-redacted-documents"

    import aioboto3

    session = aioboto3.Session()
    async with session.client(
        "s3",
        region_name=storage_settings.aws_region,
        endpoint_url=moto_server,
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    ) as s3:
        await s3.create_bucket(Bucket=storage_settings.s3_bucket)

    yield storage_settings

    storage_settings.endpoint_url = original_endpoint
    storage_settings.s3_bucket = original_bucket
