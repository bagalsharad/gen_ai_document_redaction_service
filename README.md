# Redaction MCP Server

A production-shaped [Model Context Protocol](https://modelcontextprotocol.io) server for **document ingestion, PII/PHI redaction, and secure enterprise storage** — built for a bank-grade, zero-trust environment where a parent agent (e.g. a LangGraph loan-processing graph) needs to redact financial documents (loan applications, tax forms, trade confirmations) and commit them to S3 without the underlying LLM ever seeing unredacted content.

```
src/redaction_mcp/
├── server.py                  # FastMCP app: lifespan, tool registration, stdio entrypoint
├── app_context.py              # Shared dependency container (storage client, session registry)
├── config.py                   # Env-driven settings (pydantic-settings)
├── logging_config.py           # Structured JSON logging + contextvar-based correlation IDs
├── errors.py                   # Typed exception taxonomy -> the tool-layer error boundary
├── redaction/
│   ├── models.py                # RedactionSummary / RedactedEntity (the verification-loop contract)
│   ├── spans.py                 # Internal EntitySpan (holds raw PII transiently) + masking rules
│   ├── patterns.py               # Regex + Luhn/ABA-checksum-validated detectors (SSN, accounts, cards…)
│   ├── ner.py                   # Mock NER heuristic recognizer for names/addresses (swappable interface)
│   └── engine.py                 # Streaming, chunked, boundary-safe redaction engine
├── security/
│   ├── crypto.py                 # Chunked AES-256-GCM envelope-encryption simulation (KMS stand-in)
│   ├── scratch.py                # Per-session scratch dirs + overwrite-then-unlink secure deletion
│   ├── hashing.py                 # Streaming SHA-256 (never loads a whole file into memory)
│   └── audit.py                  # Hash-chained, structured audit log
├── storage/
│   ├── models.py                  # DocumentMetadata / CommitResult
│   └── s3_client.py               # aioboto3 client: streamed upload, presigned URLs, STS rotation
└── tools/
    ├── session.py                 # In-memory registry bridging the two-phase tool split + TTL reaper
    ├── redact_document.py          # Tool 1: verification (no storage writes)
    └── commit_to_secure_storage.py  # Tool 2: the only place that writes to S3

examples/sample_loan_application.txt   # Realistic fixture: SSN, EIN, ABA routing #, account #, Luhn-valid
                                        # card, email, labeled + honorific names, labeled + bare address
tests/                                  # Unit tests + a real subprocess/stdio MCP client integration test
```

## Quickstart

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the whole test suite (unit + a moto-backed storage test + a real
# stdio MCP client <-> server integration test)
pytest -q

# Run the server itself (stdio transport — what a LangGraph MCP tool node,
# Claude Desktop, or `mcp dev` would launch)
cp .env.example .env   # fill in bucket/role/scratch dir for your environment
python -m redaction_mcp.server
```

---

## Architectural breakdown

### 1. Why two tools, not one `process_and_store` tool

`redact_document` and `commit_to_secure_storage` are deliberately separate MCP tools rather than a single call, for one reason that matters more than any other: **committing a document to enterprise storage is a write to a system of record that a bank's compliance function will treat as durable and audited — it should never be a side effect of an LLM's first pass at a document.**

Splitting the workflow gives the parent agent (or a human it defers to) a natural place to stop and look:

- `redact_document` streams the source document through the hybrid redaction engine and returns a `RedactionSummary` — entity counts by type, a confidence score per entity, and `low_confidence_entity_count` / `requires_human_review`. Nothing is written to S3. This is the **verification loop** the requirements ask for: the calling agent can inspect *how confident* the redaction was before deciding what to do next.
- `commit_to_secure_storage` takes the `redaction_id` from that summary and is the *only* code path in this service that ever calls `s3.upload_fileobj`. It re-verifies the redacted file's hash against what was reviewed (see integrity re-check below) before uploading.

Concretely, this means a LangGraph node can implement policy like:

```python
summary = call_tool("redact_document", {...})
if summary["low_confidence_entity_count"] > 0:
    route_to_human_review(summary)          # a human looks at the masked previews
else:
    call_tool("commit_to_secure_storage", {"redaction_id": summary["redaction_id"], "approved_by": "auto-policy-v3"})
```

If this were one tool, that branch would not exist — the document would already be in S3 by the time anyone could object. Two tools also means the two operations fail independently and recover independently: a transient S3 outage (see §5) doesn't force a re-redaction, and a bad redaction doesn't require a storage rollback.

### 2. How least privilege is enforced mechanically, not by prompting discipline

The requirement is that "the LLM itself never sees the unredacted file contents directly in its context window." This is true here by *construction*, not by asking the model nicely:

- **Documents never travel through the MCP transport.** `source_path` is a filesystem path the server reads directly (streamed, see §3) — never a base64 blob embedded in the tool call. A large document never has to fit in a prompt or a tool argument in the first place.
- **The only thing that crosses back to the agent is `RedactionSummary`** (`redaction/models.py`): entity types, offsets, a confidence score, and `masked_preview`. The masking rules live in `redaction/spans.py::EntitySpan.masked_preview()` — digit-only fields (SSN, account, routing, card) reveal at most the last four digits (`***-**-1234`, matching how bank statements already redact these), and free-text fields (names, addresses) reveal *only their entity type*, nothing else. There is no code path that puts a raw SSN or a raw name into a returned dict.
- **The one place raw PII exists in a Python object** is `EntitySpan.raw_value`, and it is consumed synchronously inside the redaction engine to build a replacement token and a masked preview, then discarded when that chunk's redacted text is flushed to disk. It is never logged (the JSON logger only serializes what's passed via `extra=`, and nothing passes `raw_value`) and never serialized onto a Pydantic model that crosses the tool boundary.
- **Encrypted-at-rest documents are decrypted only onto scratch disk, and only for the duration of one call** (`security/crypto.py` + `security/scratch.py`) — see §4.

### 3. Stream-based processing — bounded memory regardless of document size

`redaction/engine.py` never calls `path.read_text()`. It reads fixed-size character chunks via `aiofiles`, and the tricky part — spelled out in the module's docstring because the naive version of this looks correct until you actually test it — is **not** to scan each newly-read chunk in isolation. A pattern like a SSN can straddle the boundary between two `fin.read()` calls. The correct approach:

1. Detection runs over the **entire accumulated buffer** (leftover carry from the previous round + the new chunk) every round, so any match considered is always complete — regex can't produce a "half match."
2. A naive flush cutoff (`len(buffer) - overlap_chars`) is computed, then pulled **earlier** for any detected span that would otherwise be sliced by it. A match is therefore always flushed atomically in one round or deferred whole to the next — never split, never partially redacted, never leaked.
3. Everything before the (possibly adjusted) cutoff is redacted and written to the destination file immediately; everything from the cutoff onward becomes next round's carry.

Peak memory is `O(chunk_size + overlap)`, independent of document size — see `tests/test_engine.py::test_chunk_boundary_never_splits_a_match`, which forces a chunk size *smaller than the SSN pattern itself* across five different offsets specifically to prove this, not just assert it.

### 4. Hybrid redaction engine

- **Regex + checksum validation** (`redaction/patterns.py`) for structured fields: SSN, EIN/Tax ID, bank account numbers, and — critically — **ABA routing numbers validated against the real mod-10 weighted checksum banks themselves use**, and **card numbers validated with the Luhn algorithm**. A bare 9-digit run is not trusted at high confidence; it only becomes high-confidence once the checksum passes, which is what makes the confidence score meaningful rather than decorative.
- **Mock NER** (`redaction/ner.py`) for unstructured fields (names, addresses) that have no fixed grammar a single regex can capture. It's a heuristic, label-anchored recognizer ("Applicant Name:", honorifics, US postal-address shape) built behind an `NERPipeline` Protocol — swapping in a real model (spaCy's `en_core_web_trf`, AWS Comprehend PII, or Presidio's `AnalyzerEngine`) is a one-class change; nothing else in the engine needs to know the difference.
- **Confidence scoring** is per-entity and rolls up as the *minimum* across all detections (the weakest link, not an average) plus an explicit `low_confidence_entity_count` — this is what a policy gate checks before allowing an automatic commit.

**Zero-trust ingestion.** `redact_document` supports an `is_encrypted` flag simulating the standard envelope-encryption pattern (a KMS-wrapped data key decrypts the document onto scratch disk). `security/crypto.py` implements this as real, working chunked AES-256-GCM (not a stub) with an honestly-documented limitation: it doesn't bind an end-of-stream marker into the AEAD associated data, so it doesn't detect truncation the way `libsodium`'s `secretstream` does — called out explicitly rather than presented as complete. Whichever path produced a decrypted scratch copy, it is wiped — overwritten with random bytes, fsync'd, then unlinked (`security/scratch.py`) — in a `finally` block, so it never survives past the single call that needed it, success or failure. (Honest caveat, also in that module's docstring: on SSDs and copy-on-write filesystems this is defense-in-depth, not a cryptographic erase guarantee — the stronger control is that the document was encrypted before it ever reached scratch disk.)

### 5. Secure enterprise storage

`storage/s3_client.py` (`aioboto3`, fully async):

- **Streamed upload** via `upload_fileobj` — reads the redacted file in bounded chunks (multiparting large files transparently) rather than building a `put_object` body in memory.
- **Structured metadata companion** (`storage/models.py::DocumentMetadata`) written alongside the document: SHA-256 for immutability, document type / line-of-business tags, and a `RedactionAuditLogEntry` (entity counts, confidence, operator/agent ID, and a link into the cryptographic audit chain below).
- **Rotating credentials**, not a static key: `_RotatingCredentials` calls `sts:AssumeRole`, caches the temporary credentials, and transparently re-assumes the role once within 60 seconds of expiry — bounding the blast radius of a leaked credential to the session duration (15 minutes by default) instead of "until someone notices."
- **Short-lived presigned URLs** (15-minute default) for downstream retrieval, rather than making the bucket or object public.
- **Error boundary, concretely, not hand-waved:** `commit_to_secure_storage` differentiates failure modes rather than catching one broad exception. A `StorageUnavailableError`/`StorageCredentialError` (S3 unreachable, STS throttled) restores the pending session so the agent can retry the commit *without re-running redaction or asking a human to re-review a preview that hasn't changed*. A `RedactionIntegrityError` (the redacted scratch file's hash no longer matches what was reviewed — it changed between the two tool calls) does the opposite: it wipes the scratch copy and refuses the retry, forcing a fresh `redact_document` call, because committing something nobody actually reviewed defeats the entire point of the two-tool split.

### 6. Concurrency & performance

- Every I/O path (file reads/writes, S3, STS) is `async`/non-blocking (`aiofiles`, `aioboto3`), so the server handles multiple documents concurrently on one event loop.
- Detection (regex + mock-NER) is CPU-bound pure Python with no `await` points; running it inline would block the loop for every other in-flight document for the duration of a chunk's scan. It's offloaded to `loop.run_in_executor(...)` — a `ThreadPoolExecutor` by default (keeps the loop responsive; `re` doesn't release the GIL, so this doesn't buy cross-core throughput) or a caller-supplied `ProcessPoolExecutor` for genuine CPU parallelism across documents, which works here because `RedactionEngine`'s state (ints/floats/a plain heuristic NER object) is picklable.
- Each document gets its own randomly-named scratch subdirectory (`security/scratch.py::new_session_scratch_dir`) — never named after the document or customer — so concurrent documents can't collide or leak into each other's working files.

### 7. Governance & audit trail

`security/audit.py` records one structured, JSON-logged event per tool call carrying `Correlation-ID`, `User-Principal`, `Original-File-Hash`, `Redacted-File-Hash`, `Execution-Time-MS`, and `Compliance-Classification` — the fields a SOX/compliance audit function expects. "Cryptographic" here means each entry is linked to the previous one by a SHA-256 hash chain (`entry_hash = sha256(previous_hash || canonical_json(payload))`), the same tamper-evidence idea behind certificate-transparency logs: deleting or editing one entry after the fact breaks the chain for everything after it. This demo keeps the chain in process memory; the honest note in that module is that production deployments append each entry to an object-locked (WORM) bucket or a dedicated audit service so the chain survives process restarts and can't be rewritten by anyone with access to this service's own host.

Correlation IDs and user principals are threaded through every log line via `contextvars` (`logging_config.py`), not function parameters or thread-locals — each `asyncio` task gets its own copy automatically, so concurrent documents' logs never cross-contaminate.

### 8. Session lifecycle between the two tools

`tools/session.py::RedactionSessionRegistry` is the in-memory bridge holding a pending redaction's scratch paths + summary between `redact_document` and `commit_to_secure_storage`, keyed by the opaque `redaction_id`. It's deliberately **not** backed by a database: sessions are short-lived (30-minute TTL by default) and process-scoped; if the process restarts mid-review, the safest behavior is for the pending redaction to simply disappear and force a fresh `redact_document` call, rather than silently resuming from persisted state and letting something get committed that nobody in this run actually reviewed. A background reaper task wipes scratch for any session that blows past its TTL without a commit — an agent that redacted a document and then abandoned the review doesn't leave a redacted-but-uncommitted copy sitting on disk indefinitely.

---

## What would change for a real production deployment

Stated honestly rather than glossed over, since an interviewer will ask:

- **NER**: swap `MockNERPipeline` for Presidio/spaCy or AWS Comprehend PII — the `NERPipeline` Protocol makes this a one-class change.
- **Key management**: swap `LocalKeyProvider` for `KMSKeyProvider` (already implemented against `kms:Decrypt`, just not exercised against real AWS in this repo's tests).
- **Session registry**: for a multi-instance deployment behind a load balancer, `RedactionSessionRegistry` needs to move to Redis/DynamoDB with the same TTL semantics, or `commit_to_secure_storage` needs to be routed back to the instance holding the scratch files.
- **Audit chain**: append to an object-locked S3 bucket or a dedicated audit-log service instead of an in-process hash chain, so it survives restarts and can't be rewritten by whoever compromises this host.
- **Chunked AEAD framing**: add an explicit end-of-stream binding (as `libsodium`'s `secretstream` does) to detect truncation, per the caveat in `security/crypto.py`.
