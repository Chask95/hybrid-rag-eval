"""Answer generators: offline extractive baseline, Gemini Interactions API, and OpenAI-compatible."""

from __future__ import annotations

import json
import re
from typing import Protocol

import httpx

from hybrid_rag_eval.config import Settings
from hybrid_rag_eval.embeddings import tokenize
from hybrid_rag_eval.models import DraftAnswer, RetrievedChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_SYSTEM_PROMPT = (
    "You are a technical documentation assistant. Answer ONLY using facts explicitly "
    "present in the supplied context chunks. Cite chunk IDs inline like [doc::c001] and "
    "list every used chunk ID in cited_chunk_ids. If the context does not answer the "
    "question, state clearly that the corpus lacks sufficient information and return an "
    "empty cited_chunk_ids list."
)


class AnswerGenerator(Protocol):
    """Protocol implemented by all grounded answer generators."""

    def generate(self, query: str, contexts: list[RetrievedChunk]) -> DraftAnswer:
        """Produce a DraftAnswer citing retrieved chunks."""
        ...


class ExtractiveGroundedGenerator:
    """Zero-API-key extractive generator that selects top query-relevant context sentences."""

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def generate(self, query: str, contexts: list[RetrievedChunk]) -> DraftAnswer:
        if not contexts:
            return DraftAnswer(answer="No relevant context was retrieved.", cited_chunk_ids=[])

        query_terms = set(tokenize(query, drop_stopwords=True))
        scored: list[tuple[float, int, str, str]] = []

        for rank, item in enumerate(contexts):
            raw_parts = _SENTENCE_SPLIT_RE.split(item.chunk.text)
            for part in raw_parts:
                sentence = re.sub(r"^[-*+]\s+", "", part.strip()).strip()
                if len(sentence) < 20 or sentence.startswith("#") or sentence.startswith("```"):
                    continue
                terms = set(tokenize(sentence, drop_stopwords=True))
                if not terms:
                    continue
                overlap = len(query_terms & terms)
                if overlap == 0:
                    continue
                score = overlap / max(1.0, len(query_terms) ** 0.5)
                score += 0.15 / (rank + 1)
                scored.append((score, rank, item.chunk.chunk_id, sentence))

        if not scored:
            top_item = contexts[0]
            fallback_line = next(
                (
                    ln.strip()
                    for ln in top_item.chunk.text.splitlines()
                    if ln.strip()
                    and not ln.strip().startswith("#")
                    and not ln.strip().startswith("```")
                ),
                top_item.chunk.text.strip()[:220],
            )
            return DraftAnswer(
                answer=f"{fallback_line} [{top_item.chunk.chunk_id}]",
                cited_chunk_ids=[top_item.chunk.chunk_id],
            )

        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        chosen: list[tuple[str, str]] = []
        seen_text: set[str] = set()
        cited_ids: list[str] = []

        for _, _, chunk_id, sentence in scored:
            norm = sentence.lower()
            if norm in seen_text:
                continue
            seen_text.add(norm)
            chosen.append((chunk_id, sentence))
            if chunk_id not in cited_ids:
                cited_ids.append(chunk_id)
            if len(chosen) >= self.max_sentences:
                break

        answer_text = " ".join(f"{sent.rstrip('.')} [{cid}]." for cid, sent in chosen)
        return DraftAnswer(answer=answer_text, cited_chunk_ids=cited_ids)


def _format_contexts(contexts: list[RetrievedChunk]) -> str:
    sections = []
    for item in contexts:
        c = item.chunk
        sections.append(
            f"[{c.chunk_id}] ({c.source_path}:{c.start_line}-{c.end_line} | {c.section_path})\n{c.text}"
        )
    return "\n\n---\n\n".join(sections)


class GeminiGenerator:
    """Grounded generator calling the Gemini Interactions API with strict JSON schema output."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-helium") -> None:
        self._api_key = api_key
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise ImportError(
                    "google-genai is required for GeminiGenerator. "
                    "Install it with: pip install 'hybrid-rag-eval[gemini]'"
                ) from exc
            self._client = genai.Client(api_key=self._api_key) if self._api_key else genai.Client()
        return self._client

    def generate(self, query: str, contexts: list[RetrievedChunk]) -> DraftAnswer:
        client = self._get_client()
        prompt = f"Question: {query}\n\nContext:\n{_format_contexts(contexts)}"
        interaction = client.interactions.create(
            model=self.model,
            system_instruction=_SYSTEM_PROMPT,
            input=prompt,
            store=False,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": DraftAnswer.model_json_schema(),
            },
        )
        raw = interaction.output_text or "{}"
        return DraftAnswer.model_validate_json(raw)


class OpenAICompatGenerator:
    """Grounded generator calling an OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 45.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._timeout_s = timeout_s
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"

    def generate(self, query: str, contexts: list[RetrievedChunk]) -> DraftAnswer:
        prompt = f"Question: {query}\n\nContext:\n{_format_contexts(contexts)}"
        body = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "draft_answer",
                    "schema": DraftAnswer.model_json_schema(),
                },
            },
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=self._timeout_s) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers,
                json=body,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        return DraftAnswer.model_validate(json.loads(content))


def build_answer_generator(settings: Settings) -> AnswerGenerator:
    """Construct the configured AnswerGenerator from Settings."""
    if settings.generation_provider == "extractive":
        return ExtractiveGroundedGenerator()
    if settings.generation_provider == "gemini":
        return GeminiGenerator(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if settings.generation_provider == "openai-compat":
        return OpenAICompatGenerator(
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            api_key=settings.openai_api_key,
        )
    raise ValueError(f"Unsupported generation provider: {settings.generation_provider}")
