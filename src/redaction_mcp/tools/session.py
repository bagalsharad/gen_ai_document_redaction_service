"""
In-memory registry bridging the two-phase `redact_document` ->
`commit_to_secure_storage` tool split (see the architecture notes in the
top-level README for *why* the split exists). A `redaction_id` here is the
opaque handle the calling agent holds between the two calls -- it never
carries the document content itself, only a pointer to server-side scratch
state that hasn't been committed yet.

Deliberately **not** backed by a database: sessions are short-lived (default
TTL 30 minutes) and scoped to this single server process. If the process
restarts mid-review, the safest behavior is for the pending redaction to
simply disappear and force the agent to re-run `redact_document` -- silently
resuming a redaction from persisted state after a crash would let a document
get committed to secure storage without anyone in this run actually having
reviewed its redaction preview, which defeats the human-in-the-loop point of
splitting the tools in the first place.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from redaction_mcp.errors import RedactionSessionExpiredError
from redaction_mcp.redaction.models import RedactionSummary
from redaction_mcp.security.scratch import secure_delete_tree

logger = logging.getLogger(__name__)


@dataclass
class PendingRedaction:
    redaction_id: str
    scratch_dir: Path
    redacted_file_path: Path
    summary: RedactionSummary
    correlation_id: str
    user_principal: str
    created_at_monotonic: float


class RedactionSessionRegistry:
    def __init__(self, ttl_seconds: int) -> None:
        self._sessions: dict[str, PendingRedaction] = {}
        self._ttl_seconds = ttl_seconds
        self._lock = asyncio.Lock()

    async def put(self, pending: PendingRedaction) -> None:
        async with self._lock:
            self._sessions[pending.redaction_id] = pending

    async def get_active(self, redaction_id: str) -> PendingRedaction:
        """
        Look up a pending redaction, raising if it's missing or past TTL.
        Does *not* remove it -- callers that are about to consume it (commit)
        should use `pop_active` instead so a session can't be committed twice.
        """
        async with self._lock:
            pending = self._sessions.get(redaction_id)
        self._raise_if_invalid(redaction_id, pending)
        return pending  # type: ignore[return-value]

    async def pop_active(self, redaction_id: str) -> PendingRedaction:
        async with self._lock:
            pending = self._sessions.pop(redaction_id, None)
        self._raise_if_invalid(redaction_id, pending)
        return pending  # type: ignore[return-value]

    def _raise_if_invalid(self, redaction_id: str, pending: PendingRedaction | None) -> None:
        if pending is None:
            raise RedactionSessionExpiredError(
                f"No pending redaction found for redaction_id={redaction_id!r} "
                "-- it may have already been committed, expired, or never existed."
            )
        if time.monotonic() - pending.created_at_monotonic > self._ttl_seconds:
            raise RedactionSessionExpiredError(
                f"redaction_id={redaction_id!r} exceeded its {self._ttl_seconds}s review TTL "
                "-- scratch has been wiped; re-run redact_document."
            )

    async def reap_expired(self) -> list[PendingRedaction]:
        """
        Remove and return every session past its TTL. Callers (the
        background reaper loop) are responsible for actually wiping the
        scratch directories -- kept out of this method so the registry
        itself never touches the filesystem, only in-memory bookkeeping.
        """
        now = time.monotonic()
        async with self._lock:
            expired_ids = [
                rid for rid, pending in self._sessions.items() if now - pending.created_at_monotonic > self._ttl_seconds
            ]
            return [self._sessions.pop(rid) for rid in expired_ids]

    async def run_reaper_loop(self, interval_seconds: int = 60) -> None:
        """
        Background task started from the server's lifespan context. Ensures
        that an agent which called `redact_document` but then abandoned the
        review (crashed, timed out, decided not to proceed) doesn't leave
        redacted-but-uncommitted scratch files sitting on disk indefinitely.
        """
        while True:
            await asyncio.sleep(interval_seconds)
            for pending in await self.reap_expired():
                await secure_delete_tree(pending.scratch_dir)
                logger.warning(
                    "redaction_session_ttl_expired_wiped",
                    extra={
                        "redaction_id": pending.redaction_id,
                        "correlation_id": pending.correlation_id,
                    },
                )
