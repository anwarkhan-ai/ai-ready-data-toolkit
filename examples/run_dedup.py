"""Example: document-level deduplication.

Demonstrates exact-match dedup and near-duplicate dedup using SimHash on
a small synthetic corpus that contains both kinds of duplicates.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ai_ready_data.dedup import Document, document_dedup


def main() -> None:
    corpus = [
        Document(
            id="doc-1",
            content="Product X carries a standard warranty of 24 months from the date of purchase.",
        ),
        Document(
            id="doc-2",
            # Exact duplicate of doc-1
            content="Product X carries a standard warranty of 24 months from the date of purchase.",
        ),
        Document(
            id="doc-3",
            # Near-duplicate of doc-1
            content="Product X has a standard warranty of 24 months starting from the purchase date.",
        ),
        Document(
            id="doc-4",
            content="Product Y is manufactured at the Iowa facility, where quality control is in-house.",
        ),
        Document(
            id="doc-5",
            content="Model Z supports towing up to 7,500 pounds with the optional towing package.",
        ),
    ]

    kept, report = document_dedup(corpus, hamming_threshold=8)

    print(f"Input documents:  {len(corpus)}")
    print(f"Kept documents:   {len(kept)}")
    print(report.summary())
    print()

    print("Kept ids:", [d.id for d in kept])
    print()

    if report.exact_duplicates_dropped:
        print("Exact duplicates dropped:")
        for dropped, kept_id in report.exact_duplicates_dropped.items():
            print(f"  {dropped} -> duplicate of {kept_id}")

    if report.near_duplicates_dropped:
        print("Near duplicates dropped:")
        for dropped, (kept_id, dist) in report.near_duplicates_dropped.items():
            print(f"  {dropped} -> near-duplicate of {kept_id} (hamming distance {dist})")


if __name__ == "__main__":
    main()
