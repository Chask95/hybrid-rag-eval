"""Additional edge-case tests for metrics, empty indexes, API error handling, and OpenAI-compat generation."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from hybrid_rag_eval.api import create_app
from hybrid_rag_eval.embeddings import LocalHashEmbeddingProvider
from hybrid_rag_eval.evaluator import (
    _compute_mrr_at_k,
    _compute_ndcg_at_k,
    _compute_recall_at_k,
)
from hybrid_rag_eval.generator import OpenAICompatGenerator
from hybrid_rag_eval.models import Chunk, DraftAnswer, RetrievedChunk
from hybrid_rag_eval.store import BM25Index, SQLiteVectorStore
from hybrid_rag_eval.verifier import CitationVerifier


def test_ranking_metrics_handle_partial_and_missing_hits() -> None:
    expected = {"doc_a", "doc_b"}
    assert _compute_recall_at_k(["doc_c", "doc_a", "doc_d"], expected, 3) == 0.5
    assert _compute_mrr_at_k(["doc_c", "doc_a", "doc_b"], expected, 3) == 0.5
    assert _compute_mrr_at_k(["doc_c", "doc_d"], expected, 2) == 0.0
    assert 0.0 < _compute_ndcg_at_k(["doc_c", "doc_a", "doc_b"], expected, 3) < 1.0
    assert _compute_ndcg_at_k(["doc_a", "doc_a"], expected, 2) < 1.0


def test_bm25_empty_index_returns_empty_array() -> None:
    bm25 = BM25Index()
    scores = bm25.score_all("token bucket")
    assert scores.shape == (0,)


def test_verifier_abstains_when_no_contexts() -> None:
    res = CitationVerifier().verify(
        query="anything",
        draft=DraftAnswer(answer="Empty.", cited_chunk_ids=[]),
        contexts=[],
        retrieval_mode="hybrid",
        used_mmr=False,
        latency_ms=0.5,
    )
    assert res.abstained is True
    assert res.abstention_reason == "no_chunks_retrieved"


def test_api_validation_errors_on_ingest() -> None:
    store = SQLiteVectorStore(":memory:", LocalHashEmbeddingProvider(dim=128))
    client = TestClient(create_app(store=store))

    bad_req = client.post("/ingest", json={})
    assert bad_req.status_code == 400

    missing_dir = client.post("/ingest", json={"directory": "does_not_exist_dir"})
    assert missing_dir.status_code == 404

    store.close()


def test_api_ingest_blocks_directory_traversal_and_oversized_content(tmp_path) -> None:
    from hybrid_rag_eval.config import Settings

    store = SQLiteVectorStore(":memory:", LocalHashEmbeddingProvider(dim=128))
    client = TestClient(
        create_app(
            settings=Settings(max_content_chars=1000),
            store=store,
            allowed_ingest_root=tmp_path,
        )
    )

    assert client.post("/ingest", json={"directory": "/etc"}).status_code == 403
    assert client.post("/ingest", json={"directory": "../../etc"}).status_code == 403
    oversized = client.post("/ingest", json={"doc_id": "big", "content": "x" * 1001})
    assert oversized.status_code == 413

    store.close()


def test_openai_compat_generator_parses_json_schema_response() -> None:
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": '{"answer": "Rotate keys every 60 days [sec::c000].", "cited_chunk_ids": ["sec::c000"]}'
                }
            }
        ]
    }
    ctx = RetrievedChunk(
        chunk=Chunk(
            chunk_id="sec::c000",
            doc_id="sec",
            title="Secrets",
            source_path="secrets.md",
            section_path="Rotation",
            text="Service API keys rotate every 60 days.",
            start_line=1,
            end_line=2,
            chunk_index=0,
        ),
        score=0.8,
    )
    gen = OpenAICompatGenerator(base_url="http://example.local/v1", model="local-llm")
    with patch("hybrid_rag_eval.generator.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.return_value = fake_resp
        draft = gen.generate("How often do service keys rotate?", [ctx])

    assert draft.cited_chunk_ids == ["sec::c000"]
