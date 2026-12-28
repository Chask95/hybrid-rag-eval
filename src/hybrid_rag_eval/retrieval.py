"""Hybrid retriever combining BM25, dense cosine similarity, RRF fusion, and MMR reranking."""

from __future__ import annotations

import numpy as np

from hybrid_rag_eval.models import RetrievalMode, RetrievedChunk
from hybrid_rag_eval.store import SQLiteVectorStore


def reciprocal_rank_fusion(
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    rrf_k: int = 60,
    dense_weight: float = 0.5,
) -> tuple[np.ndarray, dict[int, int], dict[int, int]]:
    """Fuse BM25 and dense rankings with weighted Reciprocal Rank Fusion."""
    n = len(bm25_scores)
    bm25_order = np.argsort(-bm25_scores, kind="stable")
    dense_order = np.argsort(-dense_scores, kind="stable")

    bm25_ranks: dict[int, int] = {}
    dense_ranks: dict[int, int] = {}

    for rank_idx, doc_idx in enumerate(bm25_order, start=1):
        bm25_ranks[int(doc_idx)] = rank_idx
    for rank_idx, doc_idx in enumerate(dense_order, start=1):
        dense_ranks[int(doc_idx)] = rank_idx

    fused = np.zeros(n, dtype=np.float32)
    bm25_weight = 1.0 - dense_weight
    for i in range(n):
        bm25_contrib = (bm25_weight / (rrf_k + bm25_ranks[i])) if bm25_scores[i] > 0.0 else 0.0
        dense_contrib = (dense_weight / (rrf_k + dense_ranks[i])) if dense_scores[i] > 0.0 else 0.0
        fused[i] = bm25_contrib + dense_contrib
    return fused, bm25_ranks, dense_ranks


def mmr_select(
    candidate_indices: list[int],
    relevance_scores: np.ndarray,
    embeddings: np.ndarray,
    top_k: int,
    mmr_lambda: float = 0.75,
) -> list[int]:
    """Select diverse top-k indices via Maximal Marginal Relevance."""
    if not candidate_indices or top_k <= 0:
        return []
    if len(candidate_indices) <= 1:
        return candidate_indices[:top_k]

    rel_vals = np.array([float(relevance_scores[i]) for i in candidate_indices], dtype=np.float32)
    max_rel = float(np.max(rel_vals))
    min_rel = float(np.min(rel_vals))
    if max_rel > min_rel:
        norm_rel = (rel_vals - min_rel) / (max_rel - min_rel)
    else:
        norm_rel = np.ones_like(rel_vals)

    cand_vecs = embeddings[candidate_indices]
    sim_matrix = cand_vecs @ cand_vecs.T

    selected_pos: list[int] = [int(np.argmax(norm_rel))]
    remaining = set(range(len(candidate_indices))) - set(selected_pos)

    target = min(top_k, len(candidate_indices))
    while len(selected_pos) < target and remaining:
        best_pos = -1
        best_mmr = -1e9
        for pos in sorted(remaining):
            max_sim = max(float(sim_matrix[pos, prev]) for prev in selected_pos)
            mmr_score = mmr_lambda * float(norm_rel[pos]) - (1.0 - mmr_lambda) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_pos = pos
        selected_pos.append(best_pos)
        remaining.remove(best_pos)

    return [candidate_indices[pos] for pos in selected_pos]


class HybridRetriever:
    """Executes BM25, dense, or RRF-fused hybrid retrieval with optional MMR reranking."""

    def __init__(
        self,
        store: SQLiteVectorStore,
        rrf_k: int = 60,
        dense_weight: float = 0.5,
        mmr_lambda: float = 0.75,
        candidate_multiplier: int = 3,
    ) -> None:
        self.store = store
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.mmr_lambda = mmr_lambda
        self.candidate_multiplier = candidate_multiplier

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        use_mmr: bool = False,
    ) -> list[RetrievedChunk]:
        """Return up to `top_k` ranked chunks with component BM25 and dense scores."""
        chunks = self.store.chunks
        if not chunks or top_k <= 0:
            return []

        bm25_scores = self.store.bm25_index.score_all(query)
        query_vec = self.store.embedder.embed_query(query)
        dense_scores = (self.store.embeddings @ query_vec).astype(np.float32)

        fused_scores, bm25_ranks, dense_ranks = reciprocal_rank_fusion(
            bm25_scores=bm25_scores,
            dense_scores=dense_scores,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
        )

        if mode == "bm25":
            primary_scores = bm25_scores
        elif mode == "dense":
            primary_scores = dense_scores
        elif mode == "hybrid":
            primary_scores = fused_scores
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        order = np.argsort(-primary_scores, kind="stable")
        if use_mmr:
            pool_size = min(len(chunks), max(top_k * self.candidate_multiplier, top_k))
            candidates = [int(idx) for idx in order[:pool_size]]
            selected = mmr_select(
                candidate_indices=candidates,
                relevance_scores=primary_scores,
                embeddings=self.store.embeddings,
                top_k=top_k,
                mmr_lambda=self.mmr_lambda,
            )
        else:
            selected = [int(idx) for idx in order[:top_k]]

        return [
            RetrievedChunk(
                chunk=chunks[idx],
                score=float(primary_scores[idx]),
                bm25_score=float(bm25_scores[idx]),
                dense_score=float(dense_scores[idx]),
                bm25_rank=bm25_ranks[idx] if bm25_scores[idx] > 0.0 else None,
                dense_rank=dense_ranks[idx] if dense_scores[idx] > 0.0 else None,
            )
            for idx in selected
        ]
