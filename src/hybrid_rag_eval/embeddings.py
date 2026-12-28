"""Embedding providers: deterministic local feature hashing, Gemini, and OpenAI-compatible."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import httpx
import numpy as np

from hybrid_rag_eval.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-/.]*")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenization suitable for BM25 and hashing."""
    tokens = [tok.rstrip(".-/") for tok in _TOKEN_RE.findall(text.lower())]
    if drop_stopwords:
        return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return [t for t in tokens if len(t) > 1]


def _simple_stem(token: str) -> str:
    """Lightweight suffix stripping so morphological variants share feature space."""
    if len(token) <= 4:
        return token
    for suffix in (
        "ation",
        "ition",
        "ment",
        "ness",
        "able",
        "ible",
        "ing",
        "ies",
        "ied",
        "ers",
        "ion",
        "ed",
        "es",
        "s",
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return token[: -len(suffix)] + "y"
            return token[: -len(suffix)]
    return token


def l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a float32 2D numpy array safely."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class EmbeddingProvider(Protocol):
    """Protocol implemented by all dense embedding backends."""

    provider_name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized (N, dim) float32 array for document chunks."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return an L2-normalized (dim,) float32 vector for a query."""
        ...


class LocalHashEmbeddingProvider:
    """Zero-dependency signed feature-hashed embeddings with stems, bigrams, and char n-grams.

    Useful for deterministic local development, unit tests, and offline evaluation baselines.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim < 64:
            raise ValueError("dim must be >= 64")
        self.dim = dim
        self.provider_name = "local-hash"

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little", signed=False)
        bucket = value % self.dim
        sign = 1.0 if ((value >> 63) & 1) == 0 else -1.0
        return bucket, sign

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text, drop_stopwords=True)
        if not tokens:
            return vec

        stems = [_simple_stem(tok) for tok in tokens]

        for tok, stem in zip(tokens, stems, strict=True):
            # Exact word and stemmed word carry the strongest weights.
            b_tok, s_tok = self._hash_feature(f"w:{tok}")
            vec[b_tok] += 1.6 * s_tok

            b_stem, s_stem = self._hash_feature(f"s:{stem}")
            vec[b_stem] += 1.2 * s_stem

            # Character 3-5 n-grams capture partial matches and identifiers.
            padded = f"<{tok}>"
            for n in (3, 4, 5):
                if len(padded) < n:
                    continue
                for i in range(len(padded) - n + 1):
                    gram = padded[i : i + n]
                    b_g, s_g = self._hash_feature(f"c{n}:{gram}")
                    vec[b_g] += 0.35 * s_g

        # Word bigrams on stems boost multi-word concept similarity.
        for i in range(len(stems) - 1):
            b_bi, s_bi = self._hash_feature(f"bi:{stems[i]}_{stems[i + 1]}")
            vec[b_bi] += 0.9 * s_bi

        return l2_normalize_matrix(vec)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_single(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_single(text)


class GeminiEmbeddingProvider:
    """Gemini embedding backend using `google-genai` and `gemini-embedding-001`."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        batch_size: int = 64,
    ) -> None:
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.provider_name = f"gemini:{model}"
        self._api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise ImportError(
                    "google-genai is required for GeminiEmbeddingProvider. "
                    "Install it with: pip install 'hybrid-rag-eval[gemini]'"
                ) from exc
            self._client = genai.Client(api_key=self._api_key) if self._api_key else genai.Client()
        return self._client

    def _embed_batch(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        client = self._get_client()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dim,
                ),
            )
            vectors.extend(emb.values for emb in response.embeddings)

        matrix = np.asarray(vectors, dtype=np.float32)
        # gemini-embedding-001 requires L2 normalization for dimensions below 3072.
        return l2_normalize_matrix(matrix)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_batch([text], task_type="RETRIEVAL_QUERY")[0]


class OpenAICompatEmbeddingProvider:
    """HTTP embedding backend compatible with OpenAI, Ollama, and vLLM `/embeddings` APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        dim: int,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.provider_name = f"openai-compat:{model}"
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._timeout_s = timeout_s

    def _call(self, texts: list[str]) -> np.ndarray:
        with httpx.Client(timeout=self._timeout_s) as client:
            resp = client.post(
                f"{self.base_url}/embeddings",
                headers=self._headers,
                json={"model": self.model, "input": texts},
            )
            resp.raise_for_status()
            payload = resp.json()
        data = sorted(payload["data"], key=lambda item: item["index"])
        matrix = np.asarray([item["embedding"] for item in data], dtype=np.float32)
        if matrix.shape[1] != self.dim:
            raise ValueError(
                f"Expected embedding dim {self.dim} from {self.model}, got {matrix.shape[1]}"
            )
        return l2_normalize_matrix(matrix)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._call(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._call([text])[0]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Construct the configured EmbeddingProvider from Settings."""
    if settings.embedding_provider == "local-hash":
        return LocalHashEmbeddingProvider(dim=settings.embedding_dim)
    if settings.embedding_provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embedding_model,
            dim=settings.embedding_dim,
        )
    if settings.embedding_provider == "openai-compat":
        return OpenAICompatEmbeddingProvider(
            base_url=settings.openai_base_url,
            model=settings.openai_embedding_model,
            dim=settings.embedding_dim,
            api_key=settings.openai_api_key,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")
