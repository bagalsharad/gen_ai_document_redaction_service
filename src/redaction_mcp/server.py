"""
MCP server entrypoint: "Document Ingestion, Redaction, and Secure Storage."

Exposes exactly two tools to the calling agent -- `redact_document` and
`commit_to_secure_storage` -- deliberately kept separate rather than
collapsed into one "process and store" tool. See the architecture notes in
the top-level README for the full rationale; in short:

  * `redact_document` is side-effect-free with respect to enterprise storage.
    It streams the source document through the hybrid redaction engine and
    returns a structural preview (entity types, confidence, masked values)
    the calling agent -- or a human it defers to -- can inspect. This is the
    verification loop the requirements ask for.
  * `commit_to_secure_storage` is the only tool that writes to S3, and it
    only operates on a `redaction_id` a prior `redact_document` call
    produced. There is no code path that uploads a document without it
    having gone through redaction and review first.

This split is also what makes the least-privilege claim in the requirements
concrete rather than aspirational: the LLM driving the parent agent never
receives the unredacted document text in its context window at any point --
not on the way in (this server reads `source_path` directly off disk/scratch,
never as a tool-call argument) and not on the way out (the tool result is a
`RedactionSummary`/`CommitResult`, which by construction cannot contain raw
PII -- see `redaction/spans.py::EntitySpan.masked_preview`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP

from redaction_mcp.app_context import AppContext
from redaction_mcp.config import redaction_settings
from redaction_mcp.logging_config import configure_logging
from redaction_mcp.storage.s3_client import SecureStorageClient
from redaction_mcp.tools.commit_to_secure_storage import commit_to_secure_storage
from redaction_mcp.tools.redact_document import redact_document
from redaction_mcp.tools.session import RedactionSessionRegistry

logger = logging.getLogger(__name__)


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:  # noqa: ARG001 - required signature
    """
    Constructs the process-wide, shared dependencies (storage client,
    pending-redaction registry) once per server run, and starts the
    background task that reaps abandoned redaction sessions -- documents
    where `redact_document` ran but `commit_to_secure_storage` was never
    called within the review TTL.
    """
    configure_logging()
    logger.info("redaction_mcp_starting", extra={"scratch_dir": str(redaction_settings.scratch_dir)})

    session_registry = RedactionSessionRegistry(ttl_seconds=redaction_settings.session_ttl_seconds)
    storage_client = SecureStorageClient()
    reaper_task = asyncio.create_task(session_registry.run_reaper_loop())

    try:
        yield AppContext(storage_client=storage_client, session_registry=session_registry)
    finally:
        reaper_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reaper_task
        logger.info("redaction_mcp_stopped")


mcp_app = FastMCP(
    name="redaction-mcp",
    instructions=(
        "Tools for ingesting, redacting, and securely storing financial documents "
        "(loan applications, tax forms, trade confirmations). Always call "
        "redact_document first and inspect the returned confidence scores and "
        "entity counts before deciding whether to call commit_to_secure_storage -- "
        "low-confidence detections should be surfaced to a human reviewer rather "
        "than committed automatically."
    ),
    lifespan=app_lifespan,
)

mcp_app.add_tool(
    redact_document,
    name="redact_document",
    description=(
        "Stream a financial document through a hybrid regex + mock-NER redaction "
        "engine (SSNs/Tax IDs, bank account & routing numbers, card numbers, client "
        "names and addresses). Returns a structural preview -- entity types, "
        "offsets, confidence scores, and masked previews only, never raw PII -- for "
        "the calling agent to verify before committing to storage. Does not write "
        "to enterprise storage."
    ),
)

mcp_app.add_tool(
    commit_to_secure_storage,
    name="commit_to_secure_storage",
    description=(
        "Upload a previously-redacted document (referenced by the redaction_id "
        "returned from redact_document) plus its structured metadata companion "
        "(document hash, categorization tags, redaction audit log) to enterprise "
        "S3 storage via a short-lived presigned URL. Only ever operates on "
        "documents that have already been through redact_document."
    ),
)


def main() -> None:
    mcp_app.run(transport="stdio")


if __name__ == "__main__":
    main()
