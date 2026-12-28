"""Tests for citation verification, hallucinated citation pruning, and abstention."""

from hybrid_rag_eval.models import Chunk, DraftAnswer, RetrievedChunk
from hybrid_rag_eval.verifier import CitationVerifier


def _make_context(
    chunk_id: str, text: str, bm25: float = 6.0, dense: float = 0.55
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            doc_id=chunk_id.split("::")[0],
            title="Auth Tokens",
            source_path="auth_tokens.md",
            section_path="Auth Tokens",
            text=text,
            start_line=1,
            end_line=5,
            chunk_index=0,
        ),
        score=0.016,
        bm25_score=bm25,
        dense_score=dense,
    )


def test_verifier_accepts_grounded_answer_and_prunes_hallucinated_id() -> None:
    ctx = _make_context("auth::c000", "RS256 access tokens expire after 15 minutes.")
    draft = DraftAnswer(
        answer="RS256 access tokens expire after 15 minutes [auth::c000] [fake::c999].",
        cited_chunk_ids=["auth::c000", "fake::c999"],
    )
    res = CitationVerifier().verify(
        query="How long do RS256 access tokens live?",
        draft=draft,
        contexts=[ctx],
        retrieval_mode="hybrid",
        used_mmr=False,
        latency_ms=4.2,
    )
    assert not res.abstained
    assert [c.chunk_id for c in res.citations] == ["auth::c000"]
    assert res.dropped_citation_ids == ["fake::c999"]
    assert res.grounding_ratio >= 0.9


def test_verifier_abstains_on_ungrounded_claims() -> None:
    ctx = _make_context("auth::c000", "RS256 access tokens expire after 15 minutes.")
    draft = DraftAnswer(
        answer="Quantum penguins orbit Jupiter with espresso rockets [auth::c000].",
        cited_chunk_ids=["auth::c000"],
    )
    res = CitationVerifier().verify(
        query="access tokens expire",
        draft=draft,
        contexts=[ctx],
        retrieval_mode="hybrid",
        used_mmr=False,
        latency_ms=2.0,
    )
    assert res.abstained
    assert res.abstention_reason is not None
    assert "low_grounding_ratio" in res.abstention_reason


def test_verifier_abstains_on_out_of_scope_query() -> None:
    ctx = _make_context(
        "auth::c000", "RS256 access tokens expire after 15 minutes.", bm25=0.0, dense=0.05
    )
    draft = DraftAnswer(answer="Tokens expire [auth::c000].", cited_chunk_ids=["auth::c000"])
    res = CitationVerifier().verify(
        query="Friday catering lunch menu Seattle",
        draft=draft,
        contexts=[ctx],
        retrieval_mode="hybrid",
        used_mmr=False,
        latency_ms=1.0,
    )
    assert res.abstained
    assert res.citations == []
