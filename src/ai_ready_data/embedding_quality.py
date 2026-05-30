"""Diagnostics for the embedding model you are about to bet on.

Pattern: before you index a corpus with embedding model X, prove that
model X produces separable representations for the document classes that
matter to your application. If you cannot separate "billing" documents
from "technical-support" documents in embedding space, no amount of
retriever tuning will help downstream RAG performance.

This module computes:

- Class centroids in embedding space
- Average within-class cosine similarity
- Average between-class cosine similarity
- A simple separation ratio (between / within); higher is better

A separation ratio significantly below 1.0 is the strongest possible
signal that your embedding model is wrong for your data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class LabelledDocument:
    text: str
    label: str


@dataclass
class SeparationReport:
    per_class_centroid_sim: dict[str, float]
    cross_class_centroid_sim: float
    separation_ratio: float
    notes: list[str]

    def as_dict(self) -> dict:
        return {
            "per_class_centroid_sim": self.per_class_centroid_sim,
            "cross_class_centroid_sim": self.cross_class_centroid_sim,
            "separation_ratio": self.separation_ratio,
            "notes": self.notes,
        }


EmbeddingFn = Callable[[str], Sequence[float]]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a)) or 1.0
    db = math.sqrt(sum(y * y for y in b)) or 1.0
    return num / (da * db)


def _mean_vec(vectors: Sequence[Sequence[float]]) -> list[float]:
    n = len(vectors)
    if n == 0:
        return []
    dim = len(vectors[0])
    return [sum(v[i] for v in vectors) / n for i in range(dim)]


def evaluate_embedding_separation(
    documents: Sequence[LabelledDocument],
    embed: EmbeddingFn,
) -> SeparationReport:
    """Score how well `embed` separates the labelled document classes.

    Higher `separation_ratio` is better. A ratio of 1.0 means within-class
    similarity equals between-class similarity (no useful separation).
    Production-quality embedding models on well-labelled corpora typically
    score 1.2 to 1.8.
    """
    if len(documents) < 2:
        raise ValueError("need at least two documents")

    by_class: dict[str, list[list[float]]] = {}
    for d in documents:
        by_class.setdefault(d.label, []).append(list(embed(d.text)))

    centroids = {label: _mean_vec(vecs) for label, vecs in by_class.items()}

    # Average within-class similarity (each doc against its class centroid).
    per_class_sim: dict[str, float] = {}
    for label, vecs in by_class.items():
        if not vecs:
            continue
        centroid = centroids[label]
        sims = [_cosine(v, centroid) for v in vecs]
        per_class_sim[label] = sum(sims) / len(sims)
    mean_within = (
        sum(per_class_sim.values()) / len(per_class_sim) if per_class_sim else 0.0
    )

    # Average between-class centroid similarity.
    labels = list(centroids.keys())
    cross_sims: list[float] = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            cross_sims.append(_cosine(centroids[labels[i]], centroids[labels[j]]))
    mean_cross = sum(cross_sims) / len(cross_sims) if cross_sims else 0.0

    # Separation ratio: how much more aligned within-class vectors are
    # to their own centroid compared with how aligned the centroids are
    # to each other. Higher is better.
    separation_ratio = (
        mean_within / mean_cross if mean_cross else float("inf")
    )

    notes: list[str] = []
    if separation_ratio < 1.05:
        notes.append(
            "Low separation. The embedding model is barely distinguishing "
            "your document classes. Retrieval quality will be poor."
        )
    if any(s < 0.5 for s in per_class_sim.values()):
        low = [c for c, s in per_class_sim.items() if s < 0.5]
        notes.append(
            f"Class(es) with low within-class coherence: {low}. "
            "Check labelling consistency in those classes."
        )

    return SeparationReport(
        per_class_centroid_sim=per_class_sim,
        cross_class_centroid_sim=mean_cross,
        separation_ratio=separation_ratio,
        notes=notes,
    )
