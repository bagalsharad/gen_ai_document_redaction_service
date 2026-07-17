"""
Streaming, hybrid (regex + mock-NER) redaction engine.

Design constraints this module satisfies:

1. **Bounded memory regardless of document size.** We never call
   `path.read_text()` on the source file. Instead we read fixed-size
   character chunks via `aiofiles`, redact whatever is safe to finalize, and
   flush that to the destination file before reading the next chunk. Peak
   memory is O(chunk_size + overlap), not O(document_size).

2. **No PII pattern is ever silently split at a chunk boundary.** This is
   the subtle part, and worth spelling out precisely because the wrong
   version of this looks correct until you test it:

   It is *not* enough to detect entities within each newly-read chunk in
   isolation and merely carry the chunk's tail forward -- if you scan only
   the just-flushed slice of text, a match that starts inside that slice and
   extends past it is invisible to the regex (the pattern isn't fully
   present in a truncated string), so it's silently written to the output
   *unredacted*, and the fragment carried forward on its own is equally
   incomplete and will never complete the match either. That bug is real
   and easy to ship; see the git history of this file's tests for a
   reproduction.

   The correct approach -- what `_scan_and_flush` below does -- is to run
   detection over the **entire accumulated buffer** (carry from last round +
   the newly-read chunk) every round, so every match considered is complete
   by construction. Only *finalization* is bounded: we compute a naive flush
   cutoff (`len(buffer) - overlap_chars`), then pull that cutoff **earlier**
   for every detected span that would otherwise be sliced by it. A match is
   therefore always flushed atomically in one round or deferred whole to the
   next -- never split. `overlap_chars` (256 by default) exists purely to
   bound how much of the buffer has to be re-scanned each round; it needs to
   be at least as long as the longest pattern this engine detects (a full
   postal address, comfortably under 256 chars) so that, ordinarily, no
   adjustment is even needed and the cutoff pull-back is the rare case, not
   the common one.

3. **The event loop stays responsive under concurrent documents.** Regex
   matching and the mock-NER heuristics are CPU-bound pure-Python work that
   does not `await` anything. Running it inline would block the asyncio
   event loop for the duration of each chunk's scan, starving every other
   in-flight document. We offload it to `loop.run_in_executor(...)` --
   ThreadPoolExecutor by default (keeps the loop responsive; `re` doesn't
   release the GIL so this doesn't buy cross-core parallelism), or a
   ProcessPoolExecutor supplied by the caller for true CPU parallelism
   across documents (safe here because `RedactionEngine`'s state --
   ints/floats/a plain heuristic NER object -- is picklable).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Executor
from pathlib import Path

import aiofiles

from redaction_mcp.config import redaction_settings
from redaction_mcp.redaction.models import RedactedEntity, RedactionSummary
from redaction_mcp.redaction.ner import MockNERPipeline, NERPipeline
from redaction_mcp.redaction.patterns import ALL_REGEX_DETECTORS
from redaction_mcp.redaction.spans import EntitySpan
from redaction_mcp.security.hashing import sha256_file_streaming


def _resolve_overlapping_spans(spans: list[EntitySpan]) -> list[EntitySpan]:
    """
    Deduplicate overlapping detections (e.g. the mock-NER address matcher
    and a bare digit-run detector both firing on the same substring) by
    keeping the higher-confidence span. This is a single left-to-right
    sweep, which is correct as long as spans don't nest more than one level
    deep -- true for every detector in this module, since none of them
    produce spans long enough to fully contain another entity's span.
    """
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.start, -s.confidence, -(s.end - s.start)))
    resolved: list[EntitySpan] = []
    for span in ordered:
        if resolved and span.overlaps(resolved[-1]):
            if span.confidence > resolved[-1].confidence:
                resolved[-1] = span
            continue
        resolved.append(span)
    resolved.sort(key=lambda s: s.start)
    return resolved


def _detect_all(text: str, ner: NERPipeline) -> list[EntitySpan]:
    spans: list[EntitySpan] = []
    for detector in ALL_REGEX_DETECTORS:
        spans.extend(detector(text))
    spans.extend(ner.detect(text))
    return _resolve_overlapping_spans(spans)


def _apply_redactions(text: str, spans: list[EntitySpan]) -> str:
    """`spans` must be sorted, non-overlapping, with offsets local to `text`."""
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for span in spans:
        parts.append(text[cursor : span.start])
        parts.append(span.replacement_token())
        cursor = span.end
    parts.append(text[cursor:])
    return "".join(parts)


def _to_absolute(spans: list[EntitySpan], base_offset: int) -> list[EntitySpan]:
    return [
        EntitySpan(
            entity_type=s.entity_type,
            start=s.start + base_offset,
            end=s.end + base_offset,
            confidence=s.confidence,
            detector=s.detector,
            raw_value=s.raw_value,
        )
        for s in spans
    ]


def _scan_and_flush(
    buffer: str, overlap_chars: int, base_offset: int, ner: NERPipeline
) -> tuple[str, list[EntitySpan], str]:
    """
    The CPU-bound unit of work dispatched to the executor for every
    non-final round. Detects entities across the *entire* buffer, then
    decides how much is safe to redact-and-flush now vs. how much must
    become the next round's carry -- see the module docstring for why the
    naive `len(buffer) - overlap_chars` cutoff gets pulled earlier whenever
    a span would otherwise straddle it.

    Returns (flushed_redacted_text, absolute_offset_spans_flushed, new_carry).
    """
    spans = _detect_all(buffer, ner)

    cutoff = max(len(buffer) - overlap_chars, 0)
    for span in spans:
        if span.start < cutoff < span.end:
            cutoff = span.start

    finalize_spans = [s for s in spans if s.end <= cutoff]
    process_part = buffer[:cutoff]
    carry = buffer[cutoff:]

    redacted_text = _apply_redactions(process_part, finalize_spans)
    return redacted_text, _to_absolute(finalize_spans, base_offset), carry


def _redact_final(buffer: str, base_offset: int, ner: NERPipeline) -> tuple[str, list[EntitySpan]]:
    """
    Terminal-round variant: there is no more data coming, so the entire
    buffer is finalized -- no cutoff, no carry.
    """
    spans = _detect_all(buffer, ner)
    redacted_text = _apply_redactions(buffer, spans)
    return redacted_text, _to_absolute(spans, base_offset)


class RedactionEngine:
    def __init__(
        self,
        *,
        ner_pipeline: NERPipeline | None = None,
        executor: Executor | None = None,
        chunk_size_bytes: int | None = None,
        overlap_chars: int | None = None,
        low_confidence_threshold: float | None = None,
    ) -> None:
        self._ner = ner_pipeline or MockNERPipeline()
        self._executor = executor
        self._chunk_size = chunk_size_bytes or redaction_settings.chunk_size_bytes
        self._overlap = overlap_chars or redaction_settings.overlap_chars
        self._low_confidence_threshold = (
            low_confidence_threshold
            if low_confidence_threshold is not None
            else redaction_settings.low_confidence_threshold
        )

    async def redact_stream(
        self,
        source_path: Path,
        dest_path: Path,
        *,
        redaction_id: str,
        document_type: str,
        line_of_business: str,
    ) -> RedactionSummary:
        """
        Stream-redact `source_path` into `dest_path`, never holding more than
        one chunk (+ overlap carry) of the document in memory at a time.
        """
        loop = asyncio.get_running_loop()
        all_spans: list[EntitySpan] = []
        carry = ""
        global_offset = 0  # character offset into the *original* document

        async with (
            aiofiles.open(source_path, "r", encoding="utf-8") as fin,
            aiofiles.open(dest_path, "w", encoding="utf-8") as fout,
        ):
            while True:
                chunk = await fin.read(self._chunk_size)

                if not chunk:
                    # True EOF. Finalize whatever was still held back as
                    # carry -- there is no "next round" to combine it with
                    # anymore, so no cutoff is needed.
                    if carry:
                        redacted_text, spans = await loop.run_in_executor(
                            self._executor, _redact_final, carry, global_offset, self._ner
                        )
                        await fout.write(redacted_text)
                        all_spans.extend(spans)
                        global_offset += len(carry)
                        carry = ""
                    break

                buffer = carry + chunk

                if len(chunk) < self._chunk_size:
                    # A short read from a text-mode file object only happens
                    # at end-of-file, so this is a reliable EOF signal (not a
                    # heuristic) -- finalize the whole remaining buffer now.
                    redacted_text, spans = await loop.run_in_executor(
                        self._executor, _redact_final, buffer, global_offset, self._ner
                    )
                    await fout.write(redacted_text)
                    all_spans.extend(spans)
                    global_offset += len(buffer)
                    carry = ""
                    continue  # next fin.read() returns "" and the loop exits cleanly

                # Not EOF: detect over the full buffer, flush what's safely
                # finalized, and carry the (possibly cutoff-adjusted) rest
                # forward -- see _scan_and_flush's docstring.
                redacted_text, spans, carry = await loop.run_in_executor(
                    self._executor, _scan_and_flush, buffer, self._overlap, global_offset, self._ner
                )
                await fout.write(redacted_text)
                all_spans.extend(spans)
                global_offset += len(buffer) - len(carry)

        return await self._build_summary(
            source_path=source_path,
            dest_path=dest_path,
            redaction_id=redaction_id,
            document_type=document_type,
            line_of_business=line_of_business,
            spans=all_spans,
            bytes_processed=global_offset,
        )

    async def _build_summary(
        self,
        *,
        source_path: Path,
        dest_path: Path,
        redaction_id: str,
        document_type: str,
        line_of_business: str,
        spans: list[EntitySpan],
        bytes_processed: int,
    ) -> RedactionSummary:
        # Hashing happens after the streaming pass completes, and is itself
        # streamed (see security/hashing.py) -- so a 2 GB document never
        # costs more than the chunk buffer at any point in this pipeline.
        original_sha256, redacted_sha256 = await asyncio.gather(
            sha256_file_streaming(source_path),
            sha256_file_streaming(dest_path),
        )

        counts_by_type: dict[str, int] = {}
        for span in spans:
            counts_by_type[span.entity_type] = counts_by_type.get(span.entity_type, 0) + 1

        low_confidence_count = sum(1 for s in spans if s.confidence < self._low_confidence_threshold)
        overall_confidence = min((s.confidence for s in spans), default=1.0)

        entities = [
            RedactedEntity(
                entity_type=s.entity_type,
                start_offset=s.start,
                end_offset=s.end,
                confidence=s.confidence,
                detector=s.detector,
                masked_preview=s.masked_preview(),
            )
            for s in spans
        ]

        return RedactionSummary(
            redaction_id=redaction_id,
            entities=entities,
            counts_by_type=counts_by_type,
            total_entities=len(spans),
            overall_confidence=overall_confidence,
            low_confidence_entity_count=low_confidence_count,
            original_sha256=original_sha256,
            redacted_sha256=redacted_sha256,
            bytes_processed=bytes_processed,
            document_type=document_type,
            line_of_business=line_of_business,
        )
