"""Post-generation citation verifier and grounding-based abstention gate."""

from __future__ import annotations

import re

from hybrid_rag_eval.embeddings import tokenize
from hybrid_rag_eval.models import (
    AnswerResponse,
    Citation,
    DraftAnswer,
    RetrievalMode,
    RetrievedChunk,
)

_INLINE_CITE_RE = re.compile(r"\[([A-Za-z0-9_.\-]+::c\d+)\]")

_ABSTAIN_MESSAGE = (
    "Insufficient grounded evidence in the indexed corpus to answer this question reliably."
)


class CitationVerifier:
    """Validates cited chunk IDs, scores lexical grounding, and gates low-confidence answers."""

    def __init__(
        self,
        min_retrieval_score: float = 0.01,
        min_bm25_score: float = 0.5,
        min_dense_score: float = 0.22,
        min_grounding_ratio: float = 0.35,
        min_query_term_coverage: float = 0.34,
    ) -> None:
        self.min_retrieval_score = min_retrieval_score
        self.min_bm25_score = min_bm25_score
        self.min_dense_score = min_dense_score
        self.min_grounding_ratio = min_grounding_ratio
        self.min_query_term_coverage = min_query_term_coverage

    def verify(
        self,
        query: str,
        draft: DraftAnswer,
        contexts: list[RetrievedChunk],
        retrieval_mode: RetrievalMode,
        used_mmr: bool,
        latency_ms: float,
    ) -> AnswerResponse:
        """Verify citations and grounding ratio, abstaining when evidence is insufficient."""
        if not contexts:
            return AnswerResponse(
                query=query,
                answer=_ABSTAIN_MESSAGE,
                citations=[],
                grounding_ratio=0.0,
                abstained=True,
                abstention_reason="no_chunks_retrieved",
                retrieval_mode=retrieval_mode,
                used_mmr=used_mmr,
                top_score=0.0,
                latency_ms=round(latency_ms, 2),
            )

        top = contexts[0]
        top_score = top.score
        max_bm25 = max(item.bm25_score for item in contexts)
        max_dense = max(item.dense_score for item in contexts)

        # Compute query-term coverage across retrieved chunks to catch out-of-scope questions.
        q_terms = set(tokenize(query, drop_stopwords=True))
        corpus_terms: set[str] = set()
        for item in contexts:
            corpus_terms.update(
                tokenize(f"{item.chunk.title} {item.chunk.section_path} {item.chunk.text}")
            )
        query_coverage = (len(q_terms & corpus_terms) / len(q_terms)) if q_terms else 0.0

        low_relevance = False
        if retrieval_mode == "bm25":
            low_relevance = (
                max_bm25 < self.min_bm25_score or query_coverage < self.min_query_term_coverage
            )
        elif retrieval_mode == "dense":
            low_relevance = (
                max_dense < self.min_dense_score or query_coverage < self.min_query_term_coverage
            )
        else:
            low_relevance = (
                top_score < self.min_retrieval_score
                or (max_bm25 < self.min_bm25_score and max_dense < self.min_dense_score)
                or query_coverage < self.min_query_term_coverage
            )

        if low_relevance:
            return AnswerResponse(
                query=query,
                answer=_ABSTAIN_MESSAGE,
                citations=[],
                grounding_ratio=0.0,
                abstained=True,
                abstention_reason=(
                    f"low_retrieval_support(bm25={max_bm25:.2f},dense={max_dense:.2f},"
                    f"coverage={query_coverage:.2f})"
                ),
                retrieval_mode=retrieval_mode,
                used_mmr=used_mmr,
                top_score=round(top_score, 4),
                latency_ms=round(latency_ms, 2),
            )

        context_map = {item.chunk.chunk_id: item.chunk for item in contexts}
        raw_ids: list[str] = list(draft.cited_chunk_ids)
        for inline_id in _INLINE_CITE_RE.findall(draft.answer):
            if inline_id not in raw_ids:
                raw_ids.append(inline_id)

        valid_citations: list[Citation] = []
        dropped_ids: list[str] = []
        cited_terms: set[str] = set()

        for cid in raw_ids:
            chunk = context_map.get(cid)
            if chunk is None:
                dropped_ids.append(cid)
                continue
            cited_terms.update(tokenize(f"{chunk.title} {chunk.section_path} {chunk.text}"))
            snippet = chunk.text.replace("\n", " ").strip()
            if len(snippet) > 180:
                snippet = snippet[:177].rstrip() + "..."
            valid_citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    source_path=chunk.source_path,
                    section_path=chunk.section_path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    quote=snippet,
                )
            )

        if not valid_citations:
            return AnswerResponse(
                query=query,
                answer=_ABSTAIN_MESSAGE,
                citations=[],
                dropped_citation_ids=dropped_ids,
                grounding_ratio=0.0,
                abstained=True,
                abstention_reason="no_valid_citations",
                retrieval_mode=retrieval_mode,
                used_mmr=used_mmr,
                top_score=round(top_score, 4),
                latency_ms=round(latency_ms, 2),
            )

        # Strip bracketed citation markers before measuring answer term support.
        clean_answer = _INLINE_CITE_RE.sub("", draft.answer)
        answer_terms = set(tokenize(clean_answer, drop_stopwords=True))
        if not answer_terms:
            grounding_ratio = 0.0
        else:
            supported = answer_terms & cited_terms
            grounding_ratio = len(supported) / len(answer_terms)

        if grounding_ratio < self.min_grounding_ratio:
            return AnswerResponse(
                query=query,
                answer=_ABSTAIN_MESSAGE,
                citations=[],
                dropped_citation_ids=dropped_ids,
                grounding_ratio=round(grounding_ratio, 4),
                abstained=True,
                abstention_reason=f"low_grounding_ratio({grounding_ratio:.2f}<{self.min_grounding_ratio:.2f})",
                retrieval_mode=retrieval_mode,
                used_mmr=used_mmr,
                top_score=round(top_score, 4),
                latency_ms=round(latency_ms, 2),
            )

        return AnswerResponse(
            query=query,
            answer=draft.answer,
            citations=valid_citations,
            dropped_citation_ids=dropped_ids,
            grounding_ratio=round(grounding_ratio, 4),
            abstained=False,
            abstention_reason=None,
            retrieval_mode=retrieval_mode,
            used_mmr=used_mmr,
            top_score=round(top_score, 4),
            latency_ms=round(latency_ms, 2),
        )
