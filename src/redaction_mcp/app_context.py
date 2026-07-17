"""
The object yielded by the FastMCP server's `lifespan` context manager and
threaded through to every tool call via `ctx.request_context.lifespan_context`.

Living in its own module (rather than being defined inline in `server.py`)
avoids a circular import: `server.py` wires the FastMCP app together and
imports the tool modules, while the tool modules need this type for their
own `ctx: Context` parameter annotations.
"""

from __future__ import annotations

from dataclasses import dataclass

from redaction_mcp.storage.s3_client import SecureStorageClient
from redaction_mcp.tools.session import RedactionSessionRegistry


@dataclass
class AppContext:
    storage_client: SecureStorageClient
    session_registry: RedactionSessionRegistry
