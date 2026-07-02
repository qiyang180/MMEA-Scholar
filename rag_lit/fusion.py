from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

from rag_lit.vector_store import LiteratureVectorStore, SearchHit


QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Generate {query_count} complementary academic search queries for the "
            "single user question. Preserve the original intent. Cover useful angles "
            "such as mechanism, experimental evidence, limitations, or terminology "
            "only when relevant. Return every query in English, one query per line, "
            "and no explanation. "
            "Conversation history resolves references only; it is not factual evidence.",
        ),
        (
            "human",
            "Recent conversation:\n{history}\n\nOriginal question:\n{question}",
        ),
    ]
)


@dataclass
class FusedEvidence:
    hit: SearchHit
    rrf_score: float
    query_hit_count: int
    ranks: dict[str, int] = field(default_factory=dict)
    similarities: dict[str, float] = field(default_factory=dict)
    first_seen: int = 0

    @property
    def chunk_id(self) -> str:
        return str(self.hit.metadata.get("chunk_id", self.hit.id))

    def debug_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "paper_id": self.hit.metadata.get("paper_id", ""),
            "title": self.hit.metadata.get("title", ""),
            "section": self.hit.metadata.get("section", ""),
            "page": self.hit.metadata.get("page"),
            "rrf_score": round(self.rrf_score, 6),
            "query_hit_count": self.query_hit_count,
            "ranks": self.ranks,
            "similarities": {
                query: round(score, 4)
                for query, score in self.similarities.items()
            },
        }


@dataclass
class FusionResult:
    queries: list[str]
    evidence: list[FusedEvidence]
    ranked_results: list[tuple[str, list[SearchHit]]]


@dataclass
class FusionRanking:
    ranked: list[FusedEvidence]
    selected: list[FusedEvidence]


def parse_generated_queries(raw: str, limit: int) -> list[str]:
    queries: list[str] = []
    for line in raw.replace("```", "").splitlines():
        cleaned = re.sub(
            r"^\s*(?:[-*•]|\d+[\.\):]|query\s*\d*[:\-])\s*",
            "",
            line,
            flags=re.IGNORECASE,
        ).strip(" \t\"'")
        if not cleaned:
            continue
        if cleaned.lower() in {query.lower() for query in queries}:
            continue
        queries.append(cleaned)
        if len(queries) >= limit:
            break
    return queries


def generate_search_queries(
    question: str,
    *,
    history: str = "",
    query_count: int = 3,
    model: Any | None = None,
) -> list[str]:
    if query_count < 0 or query_count > 8:
        raise ValueError("query_count must be between 0 and 8.")
    original = question.strip()
    if not original:
        raise ValueError("Question cannot be empty.")
    if query_count == 0 or model is None:
        return [original]

    chain = (QUERY_PROMPT | model | StrOutputParser()).with_config(
        {
            "run_name": "multi_query_generation",
            "tags": ["myrag-paper", "retrieval", "multi-query"],
            "metadata": {"query_count": query_count},
        }
    )
    try:
        raw = chain.invoke(
            {
                "question": original,
                "history": history or "(none)",
                "query_count": query_count,
            }
        )
        alternatives = parse_generated_queries(raw, query_count)
    except Exception:
        alternatives = []

    queries = [original]
    for query in alternatives:
        if query.lower() != original.lower():
            queries.append(query)
    return queries


def reciprocal_rank_fusion(
    ranked_results: list[tuple[str, list[SearchHit]]],
    *,
    k: int = 60,
    top_n: int | None = None,
) -> list[FusedEvidence]:
    """Fuse ranked lists by chunk_id using 1/(k+rank), where rank starts at 1."""
    if k <= 0:
        raise ValueError("RRF k must be positive.")
    fused: dict[str, FusedEvidence] = {}
    seen_counter = 0
    for query, hits in ranked_results:
        seen_in_query: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            chunk_id = str(hit.metadata.get("chunk_id", hit.id))
            if chunk_id in seen_in_query:
                continue
            seen_in_query.add(chunk_id)
            if chunk_id not in fused:
                fused[chunk_id] = FusedEvidence(
                    hit=hit,
                    rrf_score=0.0,
                    query_hit_count=0,
                    first_seen=seen_counter,
                )
                seen_counter += 1
            item = fused[chunk_id]
            item.rrf_score += 1.0 / (k + rank)
            item.query_hit_count += 1
            item.ranks[query] = rank
            item.similarities[query] = hit.similarity
            if hit.similarity > item.hit.similarity:
                item.hit = hit

    ranked = sorted(
        fused.values(),
        key=lambda item: (-item.rrf_score, item.first_seen, item.chunk_id),
    )
    return ranked[:top_n] if top_n is not None else ranked


def select_paper_diverse_evidence(
    ranked: list[FusedEvidence],
    *,
    top_n: int,
    max_papers: int = 3,
) -> list[FusedEvidence]:
    """Reserve one leading evidence item per paper before filling by RRF rank."""
    if top_n <= 0 or max_papers <= 0:
        raise ValueError("top_n and max_papers must be positive.")
    selected: list[FusedEvidence] = []
    selected_chunks: set[str] = set()
    seen_papers: set[str] = set()
    for item in ranked:
        paper_id = str(item.hit.metadata.get("paper_id", "")).strip()
        if not paper_id or paper_id in seen_papers:
            continue
        selected.append(item)
        selected_chunks.add(item.chunk_id)
        seen_papers.add(paper_id)
        if len(selected) >= min(top_n, max_papers):
            break
    for item in ranked:
        if len(selected) >= top_n:
            break
        if item.chunk_id not in selected_chunks:
            selected.append(item)
            selected_chunks.add(item.chunk_id)
    return selected


def _query_trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "query": inputs.get("query"),
        "top_k": inputs.get("top_k"),
        "paper_id": inputs.get("paper_id"),
    }


def _query_trace_outputs(output: list[SearchHit] | None) -> dict[str, Any]:
    hits = output or []
    return {
        "hit_count": len(hits),
        "hits": [
            {
                "rank": rank,
                "chunk_id": hit.metadata.get("chunk_id", hit.id),
                "paper_id": hit.metadata.get("paper_id", ""),
                "title": hit.metadata.get("title", ""),
                "section": hit.metadata.get("section", ""),
                "page": hit.metadata.get("page"),
                "similarity": round(hit.similarity, 6),
            }
            for rank, hit in enumerate(hits, start=1)
        ],
    }


@traceable(
    name="multi_query_vector_search",
    run_type="retriever",
    tags=["myrag-paper", "retrieval", "multi-query"],
    process_inputs=_query_trace_inputs,
    process_outputs=_query_trace_outputs,
)
def traced_search_chunks(
    store: LiteratureVectorStore,
    query: str,
    *,
    top_k: int,
    paper_id: str | None,
) -> list[SearchHit]:
    return store.search_chunks(query, top_k=top_k, paper_id=paper_id)


def _fusion_trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    ranked_results = inputs.get("ranked_results") or []
    return {
        "phase": inputs.get("phase"),
        "rrf_k": inputs.get("rrf_k"),
        "top_n": inputs.get("top_n"),
        "diversify_by_paper": inputs.get("diversify_by_paper"),
        "query_results": [
            {
                "query": query,
                "hits": [
                    {
                        "rank": rank,
                        "chunk_id": hit.metadata.get("chunk_id", hit.id),
                        "similarity": round(hit.similarity, 6),
                    }
                    for rank, hit in enumerate(hits, start=1)
                ],
            }
            for query, hits in ranked_results
        ],
    }


def _fusion_trace_outputs(output: FusionRanking | None) -> dict[str, Any]:
    if output is None:
        return {"status": "error"}
    return {
        "candidate_count": len(output.ranked),
        "ranked_candidates": [
            {"final_rank": rank, **item.debug_dict()}
            for rank, item in enumerate(output.ranked, start=1)
        ],
        "selected_chunk_ids": [item.chunk_id for item in output.selected],
    }


@traceable(
    name="multi_query_rrf_fusion",
    run_type="chain",
    tags=["myrag-paper", "retrieval", "multi-query", "rrf"],
    process_inputs=_fusion_trace_inputs,
    process_outputs=_fusion_trace_outputs,
)
def trace_fusion_ranking(
    ranked_results: list[tuple[str, list[SearchHit]]],
    *,
    rrf_k: int,
    top_n: int,
    diversify_by_paper: bool,
    phase: str,
) -> FusionRanking:
    ranked = reciprocal_rank_fusion(ranked_results, k=rrf_k)
    selected = (
        select_paper_diverse_evidence(ranked, top_n=top_n)
        if diversify_by_paper
        else ranked[:top_n]
    )
    return FusionRanking(ranked=ranked, selected=selected)


def rag_fusion_search(
    store: LiteratureVectorStore,
    question: str,
    *,
    history: str = "",
    query_count: int = 3,
    per_query_k: int = 5,
    top_n: int = 6,
    paper_id: str | None = None,
    model: Any | None = None,
    rrf_k: int = 60,
    diversify_by_paper: bool = False,
) -> FusionResult:
    if per_query_k <= 0 or top_n <= 0:
        raise ValueError("per_query_k and top_n must be positive.")
    queries = generate_search_queries(
        question,
        history=history,
        query_count=query_count,
        model=model,
    )
    ranked_results = [
        (
            query,
            traced_search_chunks(
                store,
                query,
                top_k=per_query_k,
                paper_id=paper_id,
            ),
        )
        for query in queries
    ]
    fusion_ranking = trace_fusion_ranking(
        ranked_results,
        rrf_k=rrf_k,
        top_n=top_n,
        diversify_by_paper=diversify_by_paper,
        phase="tool_retrieval",
    )
    return FusionResult(
        queries=queries,
        evidence=fusion_ranking.selected,
        ranked_results=ranked_results,
    )
