"""
Structured JSON logging + request-scoped correlation context.

Bank-grade audit requirements mean every log line must be machine-parsable
(SIEM ingestion, log-based alerting) and must carry a Correlation-ID that ties
together every step of one document's journey -- ingestion, redaction,
storage commit -- even though those steps run as independent async tasks that
may interleave with other documents' processing on the same event loop.

We use `contextvars` (not thread-locals, not function parameters) for the
correlation id / user principal because:
  1. asyncio tasks each get their own copy of the context automatically, so
     concurrent documents never leak correlation IDs into each other's logs.
  2. It avoids threading `correlation_id` through every function signature in
     the call graph, which would otherwise pollute the redaction engine and
     storage client with logging concerns that are orthogonal to their logic.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

correlation_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("correlation_id", default="-")
user_principal_var: contextvars.ContextVar[str] = contextvars.ContextVar("user_principal", default="-")


class JSONFormatter(logging.Formatter):
    """Renders each LogRecord as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": correlation_id_var.get(),
            "user_principal": user_principal_var.get(),
        }
        # `extra={...}` kwargs passed to logger calls land as attributes on the
        # record; anything not part of the standard LogRecord schema is
        # audit-relevant structured context (entity counts, hashes, etc).
        standard_keys = logging.LogRecord(
            "", 0, "", 0, "", None, None
        ).__dict__.keys()
        for key, value in record.__dict__.items():
            if key not in standard_keys and key not in payload:
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    """Idempotently install the JSON handler on the root logger."""
    root = logging.getLogger()
    root.setLevel(level)

    # Avoid duplicate handlers if configure_logging() is called more than
    # once (e.g. once by the MCP entrypoint, once by a test harness).
    if any(isinstance(h.formatter, JSONFormatter) for h in root.handlers):
        return

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(JSONFormatter())
    root.handlers = [handler]


def bind_request_context(correlation_id: str, user_principal: str) -> None:
    """Bind correlation id / user principal for the current asyncio task."""
    correlation_id_var.set(correlation_id)
    user_principal_var.set(user_principal)
