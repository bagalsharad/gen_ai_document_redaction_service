"""
Structured, tamper-evident audit logging.

Every document processed through either MCP tool produces exactly one audit
event carrying the fields a bank's compliance/SOX audit function expects:
`Correlation-ID`, `User-Principal`, `Original-File-Hash`, `Redacted-File-Hash`,
`Execution-Time-MS`, and `Compliance-Classification` (field names here are
snake_case for JSON-log consistency; the header-style names above are the
compliance-facing labels quoted in the runbook).

"Cryptographic" here means each audit entry is linked to the previous one by
a SHA-256 hash chain (`entry_hash = sha256(previous_hash || canonical_json(payload))`),
the same tamper-evidence pattern used by certificate-transparency logs and
WORM ledgers: an attacker who compromises the process after the fact and
tries to delete or edit one entry breaks the chain for every entry after it,
which is detectable by recomputing the chain from a trusted checkpoint. This
implementation keeps the chain in process memory for the demo; production
deployments append each entry to an object-locked (WORM) S3 bucket or a
dedicated audit-log service so the chain survives process restarts and
can't be rewritten by anyone with access to this service's own host.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone

from redaction_mcp.config import governance_settings
from redaction_mcp.logging_config import correlation_id_var, user_principal_var

logger = logging.getLogger("audit")

_GENESIS_HASH = "0" * 64


class AuditChain:
    """Append-only, hash-linked sequence of audit entries for this process."""

    def __init__(self) -> None:
        self._last_hash = _GENESIS_HASH
        self._lock = asyncio.Lock()

    async def append(self, payload: dict) -> tuple[str, str]:
        """Returns (entry_hash, previous_hash)."""
        async with self._lock:
            previous_hash = self._last_hash
            canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
            entry_hash = hashlib.sha256(previous_hash.encode("utf-8") + canonical).hexdigest()
            self._last_hash = entry_hash
            return entry_hash, previous_hash


_audit_chain = AuditChain()


async def record_audit_event(
    *,
    event: str,
    original_file_hash: str,
    redacted_file_hash: str | None,
    execution_time_ms: float,
    compliance_classification: str | None = None,
    pii_entity_counts: dict[str, int] | None = None,
    **extra_fields: object,
) -> str:
    """
    Record one audit event and return its `entry_hash` (callers surface this
    back to the calling agent so the audit trail entry for a given tool call
    can be independently looked up / verified later).
    """
    payload = {
        "event": event,
        "correlation_id": correlation_id_var.get(),
        "user_principal": user_principal_var.get(),
        "operator_agent_id": governance_settings.service_principal_id,
        "original_file_hash": original_file_hash,
        "redacted_file_hash": redacted_file_hash,
        "execution_time_ms": round(execution_time_ms, 3),
        "compliance_classification": compliance_classification
        or governance_settings.default_compliance_classification,
        "pii_entity_counts": pii_entity_counts or {},
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        **extra_fields,
    }
    entry_hash, previous_hash = await _audit_chain.append(payload)
    logger.info(
        "audit_event",
        extra={**payload, "entry_hash": entry_hash, "previous_hash": previous_hash},
    )
    return entry_hash


@dataclass
class Stopwatch:
    """Tiny helper so tool handlers can report `Execution-Time-MS` accurately."""

    _start: float = field(default_factory=time.perf_counter)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000.0


@contextmanager
def stopwatch():
    sw = Stopwatch()
    yield sw
