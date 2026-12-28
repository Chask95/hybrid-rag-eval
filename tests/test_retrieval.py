"""Tests for SQLite vector store, mixed-embedding-space guard, RRF fusion, and MMR."""

from pathlib import Path

import numpy as np
import pytest

from hybrid_rag_eval.chunking import MarkdownChunker
from hybrid_rag_eval.embeddings import LocalHashEmbeddingProvider
from hybrid_rag_eval.retrieval import HybridRetriever, mmr_select, reciprocal_rank_fusion
from hybrid_rag_eval.store import SQLiteVectorStore


def test_store_idempotent_ingestion_and_mixed_space_guard(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc_a.md").write_text(
        "# Doc A\n\nRedis token bucket rate limiter.\n", encoding="utf-8"
    )

    store = SQLiteVectorStore(db, LocalHashEmbeddingProvider(dim=128))
    first = store.ingest_directory(corpus)
    second = store.ingest_directory(corpus)
    store.close()

    assert first["documents_updated"] == 1
    assert second["documents_updated"] == 0
    assert second["documents_skipped"] == 1

    # Opening the same index with a different dimensionality must raise ValueError.
    with pytest.raises(ValueError, match="Embedding space mismatch"):
        SQLiteVectorStore(db, LocalHashEmbeddingProvider(dim=256))


def test_rrf_fusion_boosts_consensus_document() -> None:
    bm25 = np.array([10.0, 4.0, 0.0], dtype=np.float32)
    dense = np.array([0.2, 0.9, 0.8], dtype=np.float32)
    fused, bm25_ranks, dense_ranks = reciprocal_rank_fusion(bm25, dense, rrf_k=60, dense_weight=0.5)

    assert bm25_ranks[0] == 1
    assert dense_ranks[1] == 1
    # Item 1 is rank 2 in BM25 and rank 1 in dense, beating item 2 (no BM25 hit).
    assert fused[1] > fused[2]
    assert fused[1] > fused[0]


def test_mmr_select_prefers_diversity() -> None:
    # Candidates 0 and 1 are identical; candidate 2 is orthogonal with high relevance.
    emb = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    rel = np.array([1.0, 0.95, 0.85], dtype=np.float32)
    picked = mmr_select([0, 1, 2], rel, emb, top_k=2, mmr_lambda=0.6)
    assert picked == [0, 2]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_retriever_modes_return_ranked_chunks(mode: str) -> None:
    store = SQLiteVectorStore(":memory:", LocalHashEmbeddingProvider(dim=256))
    try:
        store.ingest_directory(Path("sample_corpus"), MarkdownChunker())
        retriever = HybridRetriever(store)
        hits = retriever.retrieve("PostgreSQL lock_timeout index concurrently", top_k=3, mode=mode)  # type: ignore[arg-type]
        assert len(hits) == 3
        assert hits[0].chunk.doc_id == "database_migrations"
    finally:
        store.close()
