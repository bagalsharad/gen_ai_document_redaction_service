"""Tests for scratch-disk secure deletion and the streaming envelope cipher."""

import base64
import os

import pytest

from redaction_mcp.security.crypto import LocalKeyProvider, StreamCipher
from redaction_mcp.security.scratch import secure_delete_file, secure_delete_tree


@pytest.mark.asyncio
async def test_secure_delete_file_removes_file(tmp_path):
    target = tmp_path / "sensitive.txt"
    target.write_text("this is unredacted PII that must not survive", encoding="utf-8")
    assert target.exists()

    await secure_delete_file(target)

    assert not target.exists()


@pytest.mark.asyncio
async def test_secure_delete_file_is_idempotent_on_missing_file(tmp_path):
    missing = tmp_path / "already_gone.txt"
    # Should not raise even though the file was never created.
    await secure_delete_file(missing)


@pytest.mark.asyncio
async def test_secure_delete_tree_removes_directory_and_contents(tmp_path):
    session_dir = tmp_path / "session-abc"
    session_dir.mkdir()
    (session_dir / "decrypted_source.txt").write_text("plaintext PII", encoding="utf-8")
    (session_dir / "redacted_output.txt").write_text("[REDACTED:SSN]", encoding="utf-8")

    await secure_delete_tree(session_dir)

    assert not session_dir.exists()


@pytest.mark.asyncio
async def test_stream_cipher_roundtrip_across_chunk_boundaries(tmp_path):
    """
    Encrypt a payload that spans several internal chunk boundaries
    (_PLAINTEXT_CHUNK_SIZE is 64 KiB) and confirm decryption reproduces the
    exact original bytes.
    """
    key = os.urandom(32)
    key_b64 = base64.b64encode(key).decode()
    provider = LocalKeyProvider(key_b64)
    data_key = await provider.get_data_key("default")

    cipher = StreamCipher(data_key)

    plaintext_path = tmp_path / "plain.txt"
    original_bytes = os.urandom(64 * 1024 * 3 + 12345)  # spans multiple chunks, uneven final chunk
    plaintext_path.write_bytes(original_bytes)

    encrypted_path = tmp_path / "plain.enc"
    await cipher.encrypt_file(plaintext_path, encrypted_path)
    assert encrypted_path.read_bytes() != original_bytes  # sanity: actually changed

    decrypted_path = tmp_path / "plain.dec"
    await cipher.decrypt_file(encrypted_path, decrypted_path)

    assert decrypted_path.read_bytes() == original_bytes


@pytest.mark.asyncio
async def test_stream_cipher_rejects_tampered_ciphertext(tmp_path):
    from redaction_mcp.errors import DocumentCorruptedError

    key = os.urandom(32)
    provider = LocalKeyProvider(base64.b64encode(key).decode())
    data_key = await provider.get_data_key("default")
    cipher = StreamCipher(data_key)

    plaintext_path = tmp_path / "plain.txt"
    plaintext_path.write_bytes(b"sensitive loan application data")
    encrypted_path = tmp_path / "plain.enc"
    await cipher.encrypt_file(plaintext_path, encrypted_path)

    # Flip a byte in the ciphertext region (past the 8-byte nonce prefix and
    # 4-byte length header) to simulate corruption/tampering in transit.
    raw = bytearray(encrypted_path.read_bytes())
    raw[20] ^= 0xFF
    encrypted_path.write_bytes(bytes(raw))

    with pytest.raises(DocumentCorruptedError):
        await cipher.decrypt_file(encrypted_path, tmp_path / "plain.dec")
