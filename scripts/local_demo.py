"""
Interactive local smoke-test: launches the *actual* MCP server as a
subprocess (stdio transport -- exactly how a LangGraph tool node, Claude
Desktop, or `mcp dev` would talk to it) and drives it through a real
`mcp.ClientSession`, printing what a human would want to see at each step.

This is not the pytest suite -- it starts a disposable local S3-compatible
server (Moto) so `commit_to_secure_storage` has somewhere real to write to,
then shows you the actual redacted document and the actual object that
landed in "S3".

Usage:
    source .venv/bin/activate
    python scripts/local_demo.py [path/to/document.txt]
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import aioboto3
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from moto.server import ThreadedMotoServer

REPO_ROOT = Path(__file__).parent.parent
DEFAULT_DOC = REPO_ROOT / "examples" / "sample_loan_application.txt"
BUCKET_NAME = "local-demo-redacted-documents"


def _print_header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def _payload(call_tool_result) -> dict:
    """Tools return a plain JSON dict as a single text content block."""
    return json.loads(call_tool_result.content[0].text)


async def main() -> None:
    source_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DOC
    if not source_path.exists():
        print(f"No such file: {source_path}")
        sys.exit(1)

    _print_header(f"SOURCE DOCUMENT: {source_path}")
    print(source_path.read_text(encoding="utf-8"))

    # 1. Spin up a disposable local S3-compatible server for this demo run.
    moto = ThreadedMotoServer(port=0)
    moto.start()
    host, port = moto.get_host_and_port()
    endpoint_url = f"http://{host}:{port}"

    session = aioboto3.Session()
    async with session.client(
        "s3",
        region_name="us-east-1",
        endpoint_url=endpoint_url,
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    ) as s3:
        await s3.create_bucket(Bucket=BUCKET_NAME)

    scratch_dir = Path("/tmp/redaction-mcp-demo-scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    server_env = {
        "PATH": "/usr/bin:/bin",
        "REDACTION_SCRATCH_DIR": str(scratch_dir),
        "STORAGE_ENDPOINT_URL": endpoint_url,
        "STORAGE_S3_BUCKET": BUCKET_NAME,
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

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as mcp_session:
                await mcp_session.initialize()

                tools = await mcp_session.list_tools()
                _print_header("TOOLS EXPOSED BY THE MCP SERVER")
                for t in tools.tools:
                    print(f"- {t.name}: {t.description[:100]}...")

                # 2. redact_document -- the verification step.
                _print_header("CALLING redact_document")
                redact_result = await mcp_session.call_tool(
                    "redact_document",
                    {
                        "source_path": str(source_path),
                        "document_type": "loan_application",
                        "line_of_business": "retail_banking",
                        "user_principal": "langgraph-agent:loan-intake-v1",
                    },
                )
                preview = _payload(redact_result)
                print(json.dumps(preview, indent=2))

                if not preview["success"]:
                    print("\nredact_document failed -- stopping demo.")
                    return

                print(f"\n--> Detected {preview['total_entities']} PII entities across "
                      f"{len(preview['counts_by_type'])} types.")
                print(f"--> Overall (minimum) confidence: {preview['overall_confidence']:.2f}")
                print(f"--> Requires human review: {preview['requires_human_review']}")
                print("\nNote what's absent from this preview: no raw SSN, no raw name, "
                      "no raw address -- only entity types, offsets, and masked previews "
                      "like the ones above. This is the entire surface area the calling "
                      "LLM ever sees for this document.")

                # 3. commit_to_secure_storage -- the write step, gated on the agent
                #    (or a human) having looked at the preview above first.
                _print_header("CALLING commit_to_secure_storage")
                commit_result = await mcp_session.call_tool(
                    "commit_to_secure_storage",
                    {
                        "redaction_id": preview["redaction_id"],
                        "approved_by": "local-demo-script",
                    },
                )
                commit_payload = _payload(commit_result)
                print(json.dumps(commit_payload, indent=2))

                if not commit_payload["success"]:
                    print("\ncommit_to_secure_storage failed -- stopping demo.")
                    return

                # 4. Prove the object is really in "S3" and really redacted.
                _print_header("FETCHING THE COMMITTED OBJECT BACK FROM S3")
                key = commit_payload["storage_uri"].split("/", 3)[-1]
                async with session.client(
                    "s3",
                    region_name="us-east-1",
                    endpoint_url=endpoint_url,
                    aws_access_key_id="testing",
                    aws_secret_access_key="testing",
                ) as s3:
                    obj = await s3.get_object(Bucket=BUCKET_NAME, Key=key)
                    body = (await obj["Body"].read()).decode("utf-8")
                print(f"Object: {commit_payload['storage_uri']}\n")
                print(body)

                _print_header("DONE")
                print(f"Presigned URL (expires {commit_payload['presigned_url_expires_at']}):")
                print(commit_payload["presigned_url"])
    finally:
        moto.stop()


if __name__ == "__main__":
    asyncio.run(main())
