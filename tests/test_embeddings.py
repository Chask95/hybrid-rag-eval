"""Tests for embedding providers including local hashing, Gemini mocking, and OpenAI-compat."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from hybrid_rag_eval.embeddings import (
    GeminiEmbeddingProvider,
    LocalHashEmbeddingProvider,
    OpenAICompatEmbeddingProvider,
    l2_normalize_matrix,
)


def test_local_hash_embeddings_deterministic_and_normalized() -> None:
    provider = LocalHashEmbeddingProvider(dim=256)
    v1 = provider.embed_query("rate limiting with retry backoff")
    v2 = provider.embed_query("rate limiting with retry backoff")
    assert v1.shape == (256,)
    assert np.allclose(v1, v2)
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-5)

    sim_related = float(v1 @ provider.embed_query("rate limit retries exponential backoff"))
    sim_unrelated = float(v1 @ provider.embed_query("catering lunch menu salad dessert"))
    assert sim_related > sim_unrelated


def test_local_hash_empty_batch() -> None:
    provider = LocalHashEmbeddingProvider(dim=128)
    mat = provider.embed_documents([])
    assert mat.shape == (0, 128)


def test_l2_normalize_handles_zero_row() -> None:
    arr = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    normed = l2_normalize_matrix(arr)
    assert np.allclose(normed[0], [0.0, 0.0])
    assert np.allclose(normed[1], [0.6, 0.8])


def test_gemini_embedding_provider_mocked_normalizes_truncated_dim() -> None:
    fake_genai = MagicMock()
    fake_types = MagicMock()
    fake_client = MagicMock()
    fake_client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[3.0, 4.0, 0.0, 0.0])]
    )
    fake_genai.Client.return_value = fake_client

    provider = GeminiEmbeddingProvider(api_key="placeholder", dim=4, model="gemini-embedding-001")
    with patch.dict(
        "sys.modules",
        {
            "google": MagicMock(genai=fake_genai),
            "google.genai": fake_genai,
            "google.genai.types": fake_types,
        },
    ):
        vec = provider.embed_query("test query")

    assert vec.shape == (4,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
    assert np.allclose(vec, [0.6, 0.8, 0.0, 0.0])


def test_openai_compat_embedding_provider_validates_dim() -> None:
    fake_resp = MagicMock()
    fake_resp.json.return_value = {"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]}
    fake_resp.raise_for_status.return_value = None

    provider = OpenAICompatEmbeddingProvider(
        base_url="http://example.local/v1",
        model="embed-model",
        dim=4,
    )
    with patch("hybrid_rag_eval.embeddings.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.return_value = fake_resp
        with pytest.raises(ValueError, match="Expected embedding dim 4"):
            provider.embed_query("hello")
