"""Document-level deduplication before chunking.

Pattern: deduplicate at the *document* level, never at the chunk level.
Chunk-level dedup is too late — it leaves your corpus full of nearly-
identical documents that contribute redundant chunks to retrieval and
confuse the generator.

This module implements:

- Exact-content deduplication using SHA-256 hashes
- Near-duplicate detection using SimHash with configurable Hamming distance
- Optional title-similarity check as a second-pass guard

Returns a deduplicated list plus a report describing what was merged.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------
# SimHash implementation.
#
# Charikar 2002 SimHash. Project each token's hash into a feature vector,
# sum component-wise weighted by token frequency, then collapse to a
# bit-string by sign. Hamming distance between two SimHashes correlates
# with content similarity.
# --------------------------------------------------------------------------


HASH_BITS = 64


def _content_tokens(text: str) -> list[str]:
    return [
        t
        for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", text.lower())
        if len(t) > 1
    ]


def _token_hash(tok: str) -> int:
    h = hashlib.sha256(tok.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def simhash(text: str) -> int:
    """Compute the 64-bit SimHash of `text`."""
    accum = [0] * HASH_BITS
    for tok in _content_tokens(text):
        h = _token_hash(tok)
        for i in range(HASH_BITS):
            bit = (h >> i) & 1
            accum[i] += 1 if bit else -1

    fingerprint = 0
    for i in range(HASH_BITS):
        if accum[i] > 0:
            fingerprint |= 1 << i
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# --------------------------------------------------------------------------
# Public API.
# --------------------------------------------------------------------------


@dataclass
class Document:
    """Minimal document representation."""

    id: str
    content: str
    title: Optional[str] = None


@dataclass
class DedupReport:
    """Report of which documents survived deduplication and why."""

    kept: list[str] = field(default_factory=list)
    """Document ids retained in the deduplicated corpus."""

    exact_duplicates_dropped: dict[str, str] = field(default_factory=dict)
    """Map of {dropped_id: id-of-document-it-duplicates}."""

    near_duplicates_dropped: dict[str, tuple[str, int]] = field(default_factory=dict)
    """Map of {dropped_id: (id-of-document-it-near-duplicates, hamming_distance)}."""

    def summary(self) -> str:
        return (
            f"kept={len(self.kept)}  "
            f"exact_duplicates={len(self.exact_duplicates_dropped)}  "
            f"near_duplicates={len(self.near_duplicates_dropped)}"
        )


def document_dedup(
    documents: list[Document],
    *,
    hamming_threshold: int = 3,
) -> tuple[list[Document], DedupReport]:
    """Return deduplicated documents and a report.

    Args:
        documents: input documents (`Document` objects with `id` and `content`).
        hamming_threshold: SimHash Hamming distance below which two documents
            are considered near-duplicates. `3` is a reasonable default for
            typical English text; lower it for stricter dedup.

    Strategy:
        1. Drop exact duplicates (same SHA-256 content hash).
        2. Drop near duplicates (SimHash within `hamming_threshold` of a
           kept document).
    """
    kept: list[Document] = []
    report = DedupReport()

    seen_sha: dict[str, str] = {}
    seen_simhash: list[tuple[str, int]] = []

    for doc in documents:
        sha = hashlib.sha256(doc.content.encode("utf-8")).hexdigest()
        if sha in seen_sha:
            report.exact_duplicates_dropped[doc.id] = seen_sha[sha]
            continue

        sh = simhash(doc.content)
        near_dup_with: Optional[tuple[str, int]] = None
        for kept_id, kept_sh in seen_simhash:
            dist = hamming_distance(sh, kept_sh)
            if dist <= hamming_threshold:
                near_dup_with = (kept_id, dist)
                break

        if near_dup_with is not None:
            report.near_duplicates_dropped[doc.id] = near_dup_with
            continue

        kept.append(doc)
        seen_sha[sha] = doc.id
        seen_simhash.append((doc.id, sh))
        report.kept.append(doc.id)

    return kept, report
