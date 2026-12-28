# Architecture Overview

## Design Goals

1. **Zero-key reproducibility**: The entire ingestion, hybrid retrieval, verification, and evaluation pipeline runs deterministically offline via `LocalHashEmbeddingProvider` and `ExtractiveGroundedGenerator`. Cloud providers (`gemini`, `openai-compat`) are plug-in backends sharing the same `EmbeddingProvider` and `AnswerGenerator` protocols.
2. **Prevent silent index corruption**: `SQLiteVectorStore` records `embedding_provider` and `embedding_dim` inside `index_metadata` and refuses to open an index with a mismatched configuration.
3. **Measure changes quantitatively**: Retrieval strategies (`bm25`, `dense`, `hybrid_rrf`, `hybrid_rrf_mmr`) are compared on identical golden QA sets measuring Recall@k, MRR@5, nDCG@5, grounding ratio, abstention accuracy, and query latency.

## Data Flow

### Ingestion
1. `MarkdownChunker` parses headings (`#`–`###`), preserves fenced code blocks intact, tracks `section_path` and 1-indexed line ranges, and emits deterministic IDs (`{doc_id}::c{index:03d}`).
2. `SQLiteVectorStore` hashes normalized document text (`SHA-256`) to skip unchanged documents on re-ingestion.
3. Embeddings are computed as L2-normalized `float32` vectors and stored as raw binary blobs in SQLite (WAL mode).
4. On cache reload, vectors stack into a contiguous `(N, dim)` NumPy matrix and `BM25Index` rebuilds token frequencies and IDF weights in memory.

### Query & Verification
1. `HybridRetriever` scores every chunk with both `BM25Okapi` (`k1=1.5, b=0.75`) and cosine dot product over normalized vectors.
2. Weighted Reciprocal Rank Fusion combines rankings using `alpha / (k + rank_dense) + (1 - alpha) / (k + rank_bm25)`, zeroing out components whose raw score is non-positive so irrelevant zero-matches cannot gain rank credit.
3. Optional MMR reranking greedily selects top-k chunks maximizing `lambda * norm_relevance - (1 - lambda) * max_similarity_to_selected` from a `3 * top_k` candidate pool.
4. `CitationVerifier` checks three gates before returning an answer:
   - Retrieval support (lexical BM25/dense score thresholds and query-term coverage)
   - Citation ID integrity (drops any ID not present in retrieved context)
   - Grounding ratio (fraction of non-stopword answer terms supported by cited chunks)

## Storage Schema

- `index_metadata(key, value)` — stores `embedding_provider` and `embedding_dim`
- `documents(doc_id, title, source_path, content_hash, chunk_count)`
- `chunks(chunk_id, doc_id, title, source_path, section_path, text, start_line, end_line, chunk_index, embedding)`

## Scaling Notes

- For corpora up to ~50k chunks (384–768 dims), contiguous NumPy matrix multiplication finishes in a few milliseconds on CPU with no external vector database daemon.
- Beyond ~100k chunks or multi-node deployments, swap `SQLiteVectorStore` for Postgres + `pgvector` or Qdrant while keeping `HybridRetriever`, `CitationVerifier`, and `EvalRunner` unchanged.
