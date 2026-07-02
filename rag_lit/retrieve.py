from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from rag_lit.config import Settings, get_settings
from rag_lit.schemas import PaperCard
from rag_lit.vector_store import LiteratureVectorStore, SearchHit


def query_from_card(path: str | Path) -> str:
    return PaperCard.load_json(path).paper_level_text()


def _content_words(text: str) -> set[str]:
    stop = {
        "about",
        "after",
        "before",
        "from",
        "into",
        "paper",
        "that",
        "their",
        "these",
        "this",
        "using",
        "which",
        "with",
    }
    return {
        word
        for word in re.findall(r"\b[a-z][a-z0-9-]{3,}\b", text.lower())
        if word not in stop
    }


def _matched_fields(query: str, paper_document: str) -> list[str]:
    query_words = _content_words(query)
    matches: list[tuple[int, str]] = []
    for line in paper_document.splitlines():
        if ":" not in line:
            continue
        field, value = line.split(":", 1)
        overlap = len(query_words & _content_words(value))
        if overlap:
            matches.append((overlap, field.strip()))
    return [field for _, field in sorted(matches, reverse=True)[:4]]


def _raw_chunk_text(document: str) -> str:
    marker = "\nText: "
    return document.split(marker, 1)[1] if marker in document else document


def _evidence(hit: SearchHit, max_chars: int = 900) -> dict[str, Any]:
    text = str(hit.metadata.get("text") or _raw_chunk_text(hit.document))
    return {
        "chunk_id": hit.metadata.get("chunk_id", hit.id),
        "section": hit.metadata.get("section", ""),
        "subsection": hit.metadata.get("subsection", ""),
        "page": hit.metadata.get("page"),
        "similarity": round(hit.similarity, 4),
        "text": text[:max_chars] + ("..." if len(text) > max_chars else ""),
    }


def related_papers(
    query: str,
    top_k: int = 10,
    evidence_per_paper: int = 2,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    settings = settings or get_settings()
    store = LiteratureVectorStore(settings)
    paper_hits = store.search_papers(query, top_k=top_k)
    results: list[dict[str, Any]] = []
    for paper_hit in paper_hits:
        paper_id = str(paper_hit.metadata["paper_id"])
        chunk_hits = store.search_chunks(
            query,
            top_k=evidence_per_paper,
            paper_id=paper_id,
        )
        best_chunk_score = max((hit.similarity for hit in chunk_hits), default=0.0)
        score = 0.75 * paper_hit.similarity + 0.25 * best_chunk_score
        fields = _matched_fields(query, paper_hit.document)
        sections = list(
            dict.fromkeys(
                str(hit.metadata.get("section", "")) for hit in chunk_hits
            )
        )
        reason_parts = ["paper-level semantic match"]
        if fields:
            reason_parts.append(f"matched fields: {', '.join(fields)}")
        if sections:
            reason_parts.append(f"evidence sections: {', '.join(sections)}")
        results.append(
            {
                "paper_id": paper_id,
                "title": paper_hit.metadata.get("title", ""),
                "similarity": round(score, 4),
                "paper_similarity": round(paper_hit.similarity, 4),
                "matched_reason": "; ".join(reason_parts),
                "top_evidence_chunks": [_evidence(hit) for hit in chunk_hits],
            }
        )
    return sorted(results, key=lambda item: item["similarity"], reverse=True)


def method_detail(
    query: str,
    top_k: int = 10,
    paper_id: str | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    settings = settings or get_settings()
    store = LiteratureVectorStore(settings)
    hits = store.search_chunks(query, top_k=top_k, paper_id=paper_id)
    grouped_rank: defaultdict[tuple[str, str], int] = defaultdict(int)
    results: list[dict[str, Any]] = []
    for hit in hits:
        group = (
            str(hit.metadata.get("paper_id", "")),
            str(hit.metadata.get("section", "")),
        )
        grouped_rank[group] += 1
        item = _evidence(hit, max_chars=1600)
        item.update(
            {
                "paper_id": group[0],
                "title": hit.metadata.get("title", ""),
                "section_group_rank": grouped_rank[group],
            }
        )
        results.append(item)
    return results


def survey_search(
    query: str,
    top_k: int = 10,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    settings = settings or get_settings()
    store = LiteratureVectorStore(settings)
    paper_hits = store.search_papers(query, top_k=top_k)
    chunk_hits = store.search_chunks(query, top_k=max(top_k * 2, 10))

    aggregate: dict[str, dict[str, Any]] = {}
    for hit in paper_hits:
        paper_id = str(hit.metadata["paper_id"])
        aggregate[paper_id] = {
            "paper_id": paper_id,
            "title": hit.metadata.get("title", ""),
            "paper_similarity": hit.similarity,
            "chunk_similarity": 0.0,
            "paper_hit": True,
            "chunk_hit": False,
            "evidence": [],
        }
    for hit in chunk_hits:
        paper_id = str(hit.metadata["paper_id"])
        item = aggregate.setdefault(
            paper_id,
            {
                "paper_id": paper_id,
                "title": hit.metadata.get("title", ""),
                "paper_similarity": 0.0,
                "chunk_similarity": 0.0,
                "paper_hit": False,
                "chunk_hit": False,
                "evidence": [],
            },
        )
        item["chunk_hit"] = True
        item["chunk_similarity"] = max(item["chunk_similarity"], hit.similarity)
        if len(item["evidence"]) < 2:
            item["evidence"].append(_evidence(hit))

    for item in aggregate.values():
        item["both_levels"] = item["paper_hit"] and item["chunk_hit"]
        item["similarity"] = round(
            0.5 * item["paper_similarity"] + 0.5 * item["chunk_similarity"],
            4,
        )
        item["paper_similarity"] = round(item["paper_similarity"], 4)
        item["chunk_similarity"] = round(item["chunk_similarity"], 4)
    ranked = sorted(
        aggregate.values(),
        key=lambda item: (item["both_levels"], item["similarity"]),
        reverse=True,
    )
    return ranked[:top_k]
