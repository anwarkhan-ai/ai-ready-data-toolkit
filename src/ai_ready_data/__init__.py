"""ai-ready-data-toolkit.

Pre-LLM data-readiness utilities for production RAG and agentic systems.

Modules:
    dedup: document-level deduplication (exact + near-duplicate).
    retrieval: similarity-scoped retrieval wrapper for filtering noisy hits.
    embedding_quality: separation diagnostics for chosen embedding models.
"""

__version__ = "0.1.0"
__author__ = "Anwar Khan"
__license__ = "MIT"

from . import dedup, retrieval, embedding_quality

__all__ = ["dedup", "retrieval", "embedding_quality"]
