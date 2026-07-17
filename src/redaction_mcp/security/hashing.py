"""
Streaming SHA-256 helpers.

Used for (a) the immutability hash recorded in the storage metadata
companion file and (b) the `Original-File-Hash` / `Redacted-File-Hash` pair
in the governance audit log. Both call sites need this to work on
multi-hundred-MB documents without loading the whole file into memory, so
this reads in fixed-size chunks and updates the digest incrementally rather
than calling `hashlib.sha256(path.read_bytes())`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import aiofiles

_HASH_CHUNK_SIZE = 1024 * 1024  # 1 MiB


async def sha256_file_streaming(path: Path) -> str:
    hasher = hashlib.sha256()
    async with aiofiles.open(path, "rb") as f:
        while True:
            chunk = await f.read(_HASH_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()
