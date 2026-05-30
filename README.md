# ai-ready-data-toolkit

> Pre-LLM data-readiness utilities: labelling helpers, embedding-quality evaluation, similarity-scoped retrieval, and document-level deduplication before chunking.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
![Python](https://img.shields.io/badge/python-3.11+-blue.svg)

---

## Why this exists

The dominant cause of disappointing production RAG systems is not the model, the prompt, or the retriever — it is the data the system was built on. Specifically: duplicated documents, inconsistent labels, no notion of similarity-scoped retrieval, and no idea what the embedding model is doing to the corpus.

This toolkit is the small set of utilities I reach for **before** indexing a document collection. The goal is to make the data RAG-ready so the downstream retrieval and generation work has a chance.

The companion essay [Why Your RAG Demo Doesn't Survive Production](https://medium.com/@anwarkhan-ai/why-your-rag-demo-doesnt-survive-production-19195e39001e) explains the methodology.

---

## What's in here

### Deduplication

- `ai_ready_data.dedup.document_dedup` — exact and near-duplicate document detection using SimHash + token-overlap fallback. Returns deduplicated documents plus a report of what was merged.

### Similarity-scoped retrieval helpers

- `ai_ready_data.retrieval.SimilarityScopedRetriever` — wraps a vector retriever with a per-query relevance floor so noisy chunks are filtered before they reach the LLM.

### Embedding-quality checks

- `ai_ready_data.embedding_quality.evaluate_embedding_separation` — measure whether your embedding model separates known-different document classes. If the separation is poor, retrieval will be poor no matter how you tune `k`.

### Labelling helpers

- `ai_ready_data.labelling` — small, opinionated helpers for hand-labelling document subsets (CLI prompts, label consistency checks, inter-annotator agreement metrics).

---

## Quick start

```bash
git clone https://github.com/anwarkhan-ai/ai-ready-data-toolkit
cd ai-ready-data-toolkit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python examples/run_dedup.py
python examples/run_embedding_separation.py
```

---

## Status

- Deduplication module: shipping
- Similarity-scoped retrieval wrapper: shipping
- Embedding-quality evaluation: shipping
- Labelling helpers: planned

---

## Related resources

- [Why Your RAG Demo Doesn't Survive Production](https://medium.com/@anwarkhan-ai/why-your-rag-demo-doesnt-survive-production-19195e39001e) — companion essay
- [rag-eval-cookbook](https://github.com/anwarkhan-ai/rag-eval-cookbook) — evaluation methodology this toolkit feeds into
- [mcp-enterprise-patterns](https://github.com/anwarkhan-ai/mcp-enterprise-patterns) — production MCP server patterns

---

## License

[MIT](LICENSE).

---

## Author

**Anwar Khan** — Production AI engineering. [anwarkhan.org](https://anwarkhan.org) · [LinkedIn](https://www.linkedin.com/in/anwar-khan-ai)
