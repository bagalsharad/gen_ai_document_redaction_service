"""
Scratch-disk lifecycle: per-document working directories and secure deletion.

Zero-trust governance requires that decrypted, unredacted document bytes
never outlive the single operation that needed them. Two things follow:

1. Every document gets its own scratch subdirectory (named by an opaque,
   non-guessable session id, not the document's real filename) with `0700`
   permissions, so a bug in one document's handling can't accidentally
   expose another concurrent document's files.
2. Deleting a file is not enough -- `os.unlink` only removes the directory
   entry; the underlying blocks are typically still readable via raw disk
   access until overwritten. We overwrite the file's contents with random
   bytes before unlinking it, which is the standard mitigation.

Honest caveat (worth stating explicitly rather than pretending otherwise):
on SSDs, copy-on-write filesystems (APFS, ZFS, Btrfs), and cloud block
storage, wear-leveling and CoW semantics mean an overwrite is not
*provably* a secure erase -- the physical medium may retain the original
block elsewhere until garbage-collected. This is defense-in-depth, not a
cryptographic guarantee; the stronger control is that documents are
encrypted at rest before they ever reach this scratch directory (see
`security/crypto.py`), so a residual block is ciphertext, not plaintext.
"""

from __future__ import annotations

import logging
import os
import secrets
import stat
from pathlib import Path

import aiofiles

from redaction_mcp.config import redaction_settings

logger = logging.getLogger(__name__)

_WIPE_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_WIPE_PASSES = 2


def new_session_scratch_dir(session_token: str | None = None) -> Path:
    """
    Create (and return) a fresh, restrictively-permissioned scratch
    directory for one document's processing session.

    The directory name is a random token, not derived from the document's
    filename or any customer-identifying value, so scratch-dir listings
    never leak which customer a given session belongs to.
    """
    token = session_token or secrets.token_urlsafe(24)
    base = redaction_settings.scratch_dir
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    session_dir = base / token
    session_dir.mkdir(mode=0o700, exist_ok=False)
    return session_dir


async def secure_delete_file(path: Path, passes: int = _WIPE_PASSES) -> None:
    """
    Overwrite `path` with random bytes (in bounded-memory chunks, so this is
    safe for large documents too) for `passes` rounds, fsync, then unlink.
    Silently no-ops if the file is already gone -- callers may call this
    defensively from multiple cleanup paths (explicit post-commit wipe *and*
    the session-TTL reaper) without needing to coordinate who wins the race.
    """
    if not path.exists():
        return

    try:
        size = path.stat().st_size
        # Ensure the file is writable before we try to overwrite it --
        # scratch files are otherwise created 0600 (owner read/write only).
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)

        for _ in range(passes):
            async with aiofiles.open(path, "r+b") as f:
                remaining = size
                while remaining > 0:
                    write_size = min(_WIPE_CHUNK_SIZE, remaining)
                    await f.write(secrets.token_bytes(write_size))
                    remaining -= write_size
                await f.flush()
                os.fsync(f.fileno())
    finally:
        path.unlink(missing_ok=True)
        logger.info("scratch_file_wiped", extra={"path": str(path)})


async def secure_delete_tree(directory: Path) -> None:
    """Recursively wipe every file under `directory`, then remove it."""
    if not directory.exists():
        return
    for child in sorted(directory.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if child.is_file() or child.is_symlink():
            await secure_delete_file(child)
        elif child.is_dir():
            child.rmdir()
    directory.rmdir()
    logger.info("scratch_session_wiped", extra={"path": str(directory)})
