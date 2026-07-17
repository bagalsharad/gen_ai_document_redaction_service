"""
Envelope-encryption simulation for documents at rest, and the streaming
cipher used to decrypt them onto scratch disk.

Zero-trust framing: by the time a document reaches this MCP server, it has
already been encrypted at rest by the upstream ingestion system using a
data key wrapped by a KMS customer master key (the standard AWS "envelope
encryption" pattern). This module models that boundary honestly:

  * `KeyProvider` is the abstraction the rest of the code depends on --
    "give me the plaintext data key for this key reference." `LocalKeyProvider`
    is a dependency-free stand-in for local development; `KMSKeyProvider`
    is the real AWS integration (calls `kms:Decrypt` on a wrapped data key
    over TLS -- the plaintext key never touches disk and only exists in
    process memory for the duration of one document's processing).
  * `StreamCipher` implements AES-256-GCM in a **chunked framing** so
    decryption never requires loading the whole ciphertext into memory --
    the same streaming constraint that drives the redaction engine's
    design applies equally here.

Known limitation, stated explicitly rather than hidden: this reference
chunked-AEAD framing does not bind "this is the final chunk" into the
authenticated data, so a sophisticated attacker who can tamper with
ciphertext in transit could truncate the stream without the truncation
being detected until the caller notices the output is short. Production
systems (e.g. libsodium's `crypto_secretstream`, or AWS S3 Encryption
Client) add an explicit end-of-stream tag to close this gap; we call it out
here rather than presenting an incomplete construction as complete.
"""

from __future__ import annotations

import base64
import os
import struct
from pathlib import Path
from typing import Protocol

import aiofiles
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from redaction_mcp.errors import DocumentCorruptedError

_NONCE_PREFIX_SIZE = 8  # random per-file
_COUNTER_SIZE = 4  # big-endian chunk counter -> 12-byte AES-GCM nonce total
_LENGTH_HEADER_SIZE = 4  # big-endian ciphertext-length prefix per chunk
_PLAINTEXT_CHUNK_SIZE = 64 * 1024
_AAD = b"redaction-mcp/v1"


class KeyProvider(Protocol):
    """Resolves an opaque key reference to a raw 32-byte AES-256 key."""

    async def get_data_key(self, key_ref: str) -> bytes: ...


class LocalKeyProvider:
    """
    Dependency-free stand-in for local development and this repo's tests.
    The key is provided directly (e.g. from `REDACTION_LOCAL_DATA_KEY_B64`)
    rather than fetched from a remote KMS.
    """

    def __init__(self, key_b64: str) -> None:
        self._key = base64.b64decode(key_b64)
        if len(self._key) != 32:
            raise ValueError("Local data key must decode to exactly 32 bytes (AES-256).")

    async def get_data_key(self, key_ref: str) -> bytes:  # noqa: ARG002 - single-key provider
        return self._key


class KMSKeyProvider:
    """
    Production key provider: unwraps a KMS-encrypted data key via
    `kms:Decrypt`. The wrapped (ciphertext) data key is what's stored
    alongside the encrypted document; only the unwrapped plaintext key
    is held in memory, and only for as long as one document's decryption
    takes.
    """

    def __init__(self, kms_client, key_id: str) -> None:  # kms_client: aiobotocore KMS client
        self._kms_client = kms_client
        self._key_id = key_id

    async def get_data_key(self, key_ref: str) -> bytes:
        """`key_ref` is the base64-encoded, KMS-wrapped ciphertext blob."""
        wrapped = base64.b64decode(key_ref)
        response = await self._kms_client.decrypt(CiphertextBlob=wrapped, KeyId=self._key_id)
        return response["Plaintext"]


class StreamCipher:
    """Chunked AES-256-GCM encrypt/decrypt with bounded memory usage."""

    def __init__(self, key: bytes) -> None:
        self._aead = AESGCM(key)

    async def encrypt_file(self, source_path: Path, dest_path: Path) -> None:
        nonce_prefix = os.urandom(_NONCE_PREFIX_SIZE)
        async with (
            aiofiles.open(source_path, "rb") as fin,
            aiofiles.open(dest_path, "wb") as fout,
        ):
            await fout.write(nonce_prefix)
            counter = 0
            while True:
                plaintext_chunk = await fin.read(_PLAINTEXT_CHUNK_SIZE)
                if not plaintext_chunk:
                    break
                nonce = nonce_prefix + struct.pack(">I", counter)
                ciphertext = self._aead.encrypt(nonce, plaintext_chunk, _AAD)
                await fout.write(struct.pack(">I", len(ciphertext)))
                await fout.write(ciphertext)
                counter += 1

    async def decrypt_file(self, source_path: Path, dest_path: Path) -> None:
        async with (
            aiofiles.open(source_path, "rb") as fin,
            aiofiles.open(dest_path, "wb") as fout,
        ):
            nonce_prefix = await fin.read(_NONCE_PREFIX_SIZE)
            if len(nonce_prefix) != _NONCE_PREFIX_SIZE:
                raise DocumentCorruptedError("Encrypted document is missing its nonce header.")

            counter = 0
            while True:
                length_header = await fin.read(_LENGTH_HEADER_SIZE)
                if not length_header:
                    break
                if len(length_header) != _LENGTH_HEADER_SIZE:
                    raise DocumentCorruptedError("Encrypted document has a truncated chunk length header.")
                (chunk_len,) = struct.unpack(">I", length_header)
                ciphertext = await fin.read(chunk_len)
                if len(ciphertext) != chunk_len:
                    raise DocumentCorruptedError("Encrypted document has a truncated ciphertext chunk.")

                nonce = nonce_prefix + struct.pack(">I", counter)
                try:
                    plaintext_chunk = self._aead.decrypt(nonce, ciphertext, _AAD)
                except Exception as exc:  # cryptography raises InvalidTag on tamper/corruption
                    raise DocumentCorruptedError(
                        "Decryption failed integrity check -- document may be corrupted or tampered with."
                    ) from exc
                await fout.write(plaintext_chunk)
                counter += 1
