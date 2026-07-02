from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chromadb

from rag_lit.config import Settings, get_settings
from rag_lit.embeddings import EmbeddingClient
from rag_lit.schemas import PaperCard, PaperChunk


@dataclass
class SearchHit:
    id: str
    document: str
    metadata: dict[str, Any]
    distance: float

    @property
    def similarity(self) -> float:
        return max(0.0, min(1.0, 1.0 - self.distance))


class LiteratureVectorStore:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: EmbeddingClient | None = None,
        client: Any | None = None,
    ):
        self.settings = settings or get_settings()
        self.settings.ensure_data_dirs()
        self.embedder = embedder or EmbeddingClient(self.settings)
        try:
            self.client = client or chromadb.PersistentClient(
                path=str(self.settings.chroma_dir)
            )
            self.papers = self.client.get_or_create_collection(
                name="papers",
                metadata={"hnsw:space": "cosine", "description": "paper-level index"},
            )
            self.chunks = self.client.get_or_create_collection(
                name="chunks",
                metadata={"hnsw:space": "cosine", "description": "chunk-level index"},
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not initialize Chroma at {self.settings.chroma_dir}: {exc}"
            ) from exc

    def upsert_paper(self, card: PaperCard) -> None:
        text = card.paper_level_text()
        vector = self.embedder.embed_documents([text])[0]
        self.papers.upsert(
            ids=[card.paper_id],
            documents=[text],
            embeddings=[vector],
            metadatas=[
                {
                    "paper_id": card.paper_id,
                    "title": card.title,
                    "year": card.year or 0,
                    "venue": card.venue,
                    "keywords": ", ".join(card.keywords),
                    "pdf_path": card.pdf_path,
                }
            ],
        )

    def upsert_chunks(self, chunks: list[PaperChunk]) -> None:
        if not chunks:
            raise ValueError("No chunks were produced; chunk-level index was not updated.")
        paper_id = chunks[0].paper_id
        old_ids: set[str] = set()
        if self.chunks.count():
            existing = self.chunks.get(where={"paper_id": paper_id}, include=[])
            old_ids = set(existing.get("ids", []))
        texts = [chunk.embedding_text() for chunk in chunks]
        vectors = self.embedder.embed_documents(texts)
        new_ids = [chunk.chunk_id for chunk in chunks]
        self.chunks.upsert(
            ids=new_ids,
            documents=texts,
            embeddings=vectors,
            metadatas=[
                {
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "paper_id": chunk.paper_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "subsection": chunk.subsection,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                }
                for chunk in chunks
            ],
        )
        stale_ids = sorted(old_ids - set(new_ids))
        if stale_ids:
            self.chunks.delete(ids=stale_ids)

    @staticmethod
    def _hits(result: dict[str, Any]) -> list[SearchHit]:
        if not result.get("ids") or not result["ids"][0]:
            return []
        return [
            SearchHit(
                id=item_id,
                document=document or "",
                metadata=metadata or {},
                distance=float(distance),
            )
            for item_id, document, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    def _query(
        self,
        collection: Any,
        query: str,
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        count = collection.count()
        if count == 0:
            return []
        n_results = min(max(1, top_k), count)
        kwargs: dict[str, Any] = {
            "query_embeddings": [self.embedder.embed_query(query)],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        try:
            return self._hits(collection.query(**kwargs))
        except Exception as exc:
            raise RuntimeError(
                "Chroma query failed. If the embedding model or dimensions changed, "
                f"rebuild data/chroma. Original error: {exc}"
            ) from exc

    def search_papers(self, query: str, top_k: int = 10) -> list[SearchHit]:
        return self._query(self.papers, query, top_k)

    def search_chunks(
        self,
        query: str,
        top_k: int = 10,
        paper_id: str | None = None,
    ) -> list[SearchHit]:
        where = {"paper_id": paper_id} if paper_id else None
        return self._query(self.chunks, query, top_k, where)

    def counts(self) -> tuple[int, int]:
        return self.papers.count(), self.chunks.count()
