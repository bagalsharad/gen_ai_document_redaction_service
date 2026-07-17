"""
Full end-to-end test: spawns the actual MCP server as a subprocess (stdio
transport, exactly how a parent agent such as a LangGraph tool node would
launch it) and drives it through a real `mcp` client session -- not calling
the Python functions directly. This is the test that actually proves "this
is a working MCP server," as opposed to unit tests that only prove the
redaction/storage logic works in isolation.

Flow exercised:
  1. `redact_document` on the bundled sample loan application.
  2. Inspect the returned structural preview (never raw PII).
  3. `commit_to_secure_storage` using the `redaction_id` from step 1.
  4. Confirm the object actually landed in the (local, Moto-backed) bucket.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import CallToolResult

REPO_ROOT = Path(__file__).parent.parent
SAMPLE_DOC = REPO_ROOT / "examples" / "sample_loan_application.txt"


def _payload(result: CallToolResult) -> dict:
    """
    Our tools return a plain JSON-serializable dict rather than a typed
    Pydantic response model, which means FastMCP emits it as a single JSON
    text content block rather than populating `structuredContent` (that
    field is only populated for typed/non-dict return annotations -- see
    the tool-layer README notes on this tradeoff). The calling agent reads
    exactly what this helper does: parse the first text block as JSON.
    """
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    return json.loads(result.content[0].text)


@pytest.mark.asyncio
async def test_full_redact_then_commit_flow_over_real_mcp_session(moto_server, tmp_path):
    import aioboto3

    bucket_name = "test-mcp-integration-bucket"
    session = aioboto3.Session()
    async with session.client(
        "s3",
        region_name="us-east-1",
        endpoint_url=moto_server,
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    ) as s3:
        await s3.create_bucket(Bucket=bucket_name)

    server_env = {
        "PATH": "/usr/bin:/bin",
        "REDACTION_SCRATCH_DIR": str(tmp_path / "scratch"),
        "STORAGE_ENDPOINT_URL": moto_server,
        "STORAGE_S3_BUCKET": bucket_name,
        "STORAGE_AWS_REGION": "us-east-1",
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
    }
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "redaction_mcp.server"],
        env=server_env,
        cwd=str(REPO_ROOT),
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as mcp_session:
            await mcp_session.initialize()

            tools = await mcp_session.list_tools()
            tool_names = {t.name for t in tools.tools}
            assert {"redact_document", "commit_to_secure_storage"} <= tool_names

            redact_result = await mcp_session.call_tool(
                "redact_document",
                {
                    "source_path": str(SAMPLE_DOC),
                    "document_type": "loan_application",
                    "line_of_business": "retail_banking",
                    "user_principal": "langgraph-agent:loan-intake-v1",
                },
            )
            assert not redact_result.isError, redact_result.content
            preview = _payload(redact_result)
            assert preview["success"] is True
            assert preview["total_entities"] > 0
            assert "SSN" in preview["counts_by_type"]

            # Least-privilege check: the tool result must never contain the
            # raw values that were redacted out of the document.
            serialized_preview = str(preview)
            assert "512-33-8890" not in serialized_preview
            assert "Whitfield" not in serialized_preview

            redaction_id = preview["redaction_id"]
            assert redaction_id

            commit_result = await mcp_session.call_tool(
                "commit_to_secure_storage",
                {
                    "redaction_id": redaction_id,
                    "approved_by": "human-reviewer:jsmith",
                },
            )
            assert not commit_result.isError, commit_result.content
            commit_payload = _payload(commit_result)
            assert commit_payload["success"] is True
            assert commit_payload["storage_uri"].startswith(f"s3://{bucket_name}/")

            # Confirm the object is really there.
            key = commit_payload["storage_uri"].split("/", 3)[-1]
            async with session.client(
                "s3",
                region_name="us-east-1",
                endpoint_url=moto_server,
                aws_access_key_id="testing",
                aws_secret_access_key="testing",
            ) as s3:
                obj = await s3.get_object(Bucket=bucket_name, Key=key)
                body = await obj["Body"].read()
                assert b"512-33-8890" not in body
                assert b"[REDACTED:SSN]" in body

            # A second commit against the same (now-consumed) redaction_id
            # must fail cleanly rather than double-uploading.
            second_commit = await mcp_session.call_tool(
                "commit_to_secure_storage",
                {"redaction_id": redaction_id, "approved_by": "human-reviewer:jsmith"},
            )
            assert not second_commit.isError
            second_payload = _payload(second_commit)
            assert second_payload["success"] is False
            assert second_payload["error"]["code"] == "redaction_session_expired"
