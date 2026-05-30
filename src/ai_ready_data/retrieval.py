"""Similarity-scoped retrieval wrapper.

Pattern: a vector retriever asked for `k=10` will return ten chunks
regardless of whether the tenth chunk has any relevance to the query.
Those low-relevance chunks then contribute noise to the LLM context.

The fix is a per-query relevance floor: ask for `k`, but only return
chunks whose similarity to the query exceeds a configurable threshold.
The threshold can be absolute (cosine ≥ 0.6) or relative ("retain chunks
whose score is at least 80% of the top hit's score").

This wrapper sits over any retriever that returns `(chunk, score)` pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass(frozen=True)
class ScoredChunk:
    chunk_id: str
    text: str
    score: float


class VectorRetriever(Protocol):
    def search(self, query: str, k: int) -> list[ScoredChunk]: ...


@dataclass
class SimilarityScopedRetriever:
    """Wrap a retriever with an absolute and a relative relevance floor."""

    inner: VectorRetriever
    min_absolute_score: float = 0.0
    """Drop any chunk whose score is below this value."""

    min_relative_score: float = 0.0
    """Drop any chunk whose score is below `min_relative_score * top_score`."""

    min_results: int = 1
    """Always return at least this many chunks (if available), even if they
    fail the relevance floor. Set to `0` to allow returning an empty list."""

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        raw = self.inner.search(query, k)
        if not raw:
            return []

        top_score = raw[0].score
        absolute_floor = self.min_absolute_score
        relative_floor = self.min_relative_score * top_score
        floor = max(absolute_floor, relative_floor)

        kept: list[ScoredChunk] = [c for c in raw if c.score >= floor]
        if len(kept) < self.min_results:
            kept = raw[: self.min_results]
        return kept


def make_top_relative_retriever(
    inner: VectorRetriever,
    *,
    relative: float = 0.8,
    min_results: int = 1,
) -> SimilarityScopedRetriever:
    """Convenience factory for the most common configuration: a relative floor."""
    return SimilarityScopedRetriever(
        inner=inner,
        min_relative_score=relative,
        min_results=min_results,
    )
