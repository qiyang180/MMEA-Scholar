from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from rag_lit.config import Settings, get_settings


class EmbeddingClient:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        if not self.settings.embedding_configured:
            raise ValueError(
                "Embedding is not configured. Set EMBEDDING_BASE_URL, "
                "EMBEDDING_API_KEY, and EMBEDDING_MODEL in .env."
            )
        kwargs: dict[str, object] = {
            "model": self.settings.embedding_model,
            "base_url": self.settings.embedding_base_url,
            "api_key": self.settings.embedding_api_key,
            "check_embedding_ctx_length": False,
            "max_retries": 2,
        }
        if self.settings.embedding_dimensions:
            kwargs["dimensions"] = self.settings.embedding_dimensions
        self._client = OpenAIEmbeddings(**kwargs)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = max(1, self.settings.embedding_batch_size)
        try:
            for start in range(0, len(texts), batch_size):
                vectors.extend(
                    self._client.embed_documents(texts[start : start + batch_size])
                )
        except Exception as exc:
            raise RuntimeError(
                "Embedding request failed. Check EMBEDDING_BASE_URL/API_KEY/MODEL, "
                f"model compatibility, and batch size. Original error: {exc}"
            ) from exc
        return vectors

    def embed_query(self, text: str) -> list[float]:
        try:
            return self._client.embed_query(text)
        except Exception as exc:
            raise RuntimeError(
                "Query embedding failed. Check EMBEDDING_BASE_URL/API_KEY/MODEL. "
                f"Original error: {exc}"
            ) from exc

