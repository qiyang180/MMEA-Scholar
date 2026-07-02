from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import traceable

from rag_lit.agent import (
    AgentDecision,
    AgentReview,
    ResearchCoordinatorAgent,
    ResearchTools,
)
from rag_lit.config import Settings, get_settings
from rag_lit.fusion import (
    FusedEvidence,
    trace_fusion_ranking,
)
from rag_lit.language import prepare_retrieval_question
from rag_lit.session import LocalSessionStore, format_recent_history
from rag_lit.vector_store import LiteratureVectorStore


QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a rigorous research-paper assistant. Answer only from the "
            "retrieved evidence. Conversation history may resolve references but is "
            "not evidence for paper facts. Use the same language as the question. "
            "Place an exact citation immediately after each verifiable claim whenever "
            "possible, using [chunk_id | section | p.page]. Never invent papers, page "
            "numbers, results, or method details. Clearly state when evidence is "
            "insufficient.",
        ),
        (
            "human",
            "Recent conversation (context only):\n{history}\n\n"
            "Original user question:\n{question}\n\n"
            "Required answer language: {answer_language}\n\n"
            "Retrieved evidence:\n{context}\n\n"
            "Provide a direct, evidence-grounded answer.",
        ),
    ]
)


@dataclass
class QAResult:
    answer: str
    retrieval_question: str
    input_language: str
    queries: list[str]
    evidence: list[FusedEvidence]
    decision: AgentDecision
    review: AgentReview
    tool_calls: int
    direct: bool
    session_id: str | None

    def debug_dict(self) -> dict[str, Any]:
        return {
            "question_mode": "direct" if self.direct else "agent",
            "agent": {
                **self.decision.model_dump(),
                "tool_calls": self.tool_calls,
                "review": self.review.model_dump(),
            },
            "input_language": self.input_language,
            "retrieval_question": self.retrieval_question,
            "queries": self.queries,
            "evidence": [item.debug_dict() for item in self.evidence],
            "session_id": self.session_id,
        }


def _chunk_text(item: FusedEvidence) -> str:
    text = item.hit.metadata.get("text")
    if text:
        return str(text)
    marker = "\nText: "
    document = item.hit.document
    return document.split(marker, 1)[1] if marker in document else document


def _evidence_block(item: FusedEvidence) -> str:
    metadata = item.hit.metadata
    section = str(metadata.get("section", "Unknown"))
    page = metadata.get("page", "?")
    citation = f"[{item.chunk_id} | {section} | p.{page}]"
    return (
        f"{citation}\n"
        f"Title: {metadata.get('title', '')}\n"
        f"Paper ID: {metadata.get('paper_id', '')}\n"
        f"Parent ID: {metadata.get('parent_id', '')}\n"
        f"Section: {section}\n"
        f"Subsection: {metadata.get('subsection', '')}\n"
        f"Text: {_chunk_text(item)}"
    )


def normalize_answer_citations(
    answer: str,
    evidence: list[FusedEvidence],
) -> str:
    """Replace model-rendered citations with canonical indexed metadata."""
    canonical = {
        item.chunk_id: (
            f"[{item.chunk_id} | "
            f"{item.hit.metadata.get('section', 'Unknown')} | "
            f"p.{item.hit.metadata.get('page', '?')}]"
        )
        for item in evidence
    }
    citation_pattern = re.compile(
        r"\[+\s*(?P<chunk_id>[^|\]\[\s]+)\s*\|\s*[^|\]]+\|\s*p\.[^\]]+\]+"
    )

    def replace(match: re.Match[str]) -> str:
        return canonical.get(match.group("chunk_id"), match.group(0))

    return citation_pattern.sub(replace, answer)


def assemble_context(
    evidence: list[FusedEvidence],
    *,
    max_chars: int = 12000,
) -> tuple[str, list[FusedEvidence]]:
    if max_chars < 500:
        raise ValueError("max_context_chars must be at least 500.")
    selected: list[FusedEvidence] = []
    seen: set[str] = set()
    used = 0
    for item in evidence:
        if item.chunk_id in seen:
            continue
        block = _evidence_block(item)
        estimated_cost = len(block) + 100
        if selected and used + estimated_cost > max_chars:
            break
        selected.append(item)
        seen.add(item.chunk_id)
        used += estimated_cost

    def render(items: list[FusedEvidence]) -> str:
        grouped: dict[tuple[str, str], list[str]] = {}
        for item in items:
            key = (
                str(item.hit.metadata.get("title", "")),
                str(item.hit.metadata.get("section", "")),
            )
            grouped.setdefault(key, []).append(_evidence_block(item))
        return "\n\n".join(
            f"## Paper: {title}\n### Section: {section}\n"
            + "\n\n".join(group_blocks)
            for (title, section), group_blocks in grouped.items()
        )

    rendered = render(selected)
    while len(rendered) > max_chars and len(selected) > 1:
        selected.pop()
        rendered = render(selected)
    if len(rendered) > max_chars and selected:
        marker_end = rendered.find("\nText: ")
        if marker_end < 0 or marker_end + len("\nText: ") >= max_chars:
            raise ValueError("Context budget is too small to preserve citation metadata.")
        rendered = rendered[:max_chars]
    return rendered, selected


def _make_chat_model(settings: Settings) -> ChatOpenAI:
    if not settings.llm_configured:
        raise ValueError(
            "LLM is not configured. Set LLM_BASE_URL, LLM_API_KEY, and "
            "LLM_MODEL in .env."
        )
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=0,
        max_retries=2,
    )


def _trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        key: inputs.get(key)
        for key in (
            "question",
            "paper_id",
            "session_id",
            "query_count",
            "per_query_k",
            "top_k",
            "direct",
        )
    }


def _trace_outputs(output: QAResult) -> dict[str, Any]:
    return {
        "answer": output.answer,
        "retrieval_question": output.retrieval_question,
        "input_language": output.input_language,
        "queries": output.queries,
        "chunk_ids": [item.chunk_id for item in output.evidence],
        "tool_calls": output.tool_calls,
        "direct": output.direct,
    }


@traceable(
    name="research_qa_workflow",
    run_type="chain",
    tags=["myrag-paper", "agentic-rag"],
    process_inputs=_trace_inputs,
    process_outputs=_trace_outputs,
)
def run_question_workflow(
    question: str,
    *,
    top_k: int = 6,
    per_query_k: int = 5,
    query_count: int = 3,
    max_context_chars: int = 12000,
    paper_id: str | None = None,
    session_id: str | None = None,
    direct: bool = False,
    settings: Settings | None = None,
    store: LiteratureVectorStore | None = None,
    model: Any | None = None,
    session_store: LocalSessionStore | None = None,
) -> QAResult:
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")
    settings = settings or get_settings()
    store = store or LiteratureVectorStore(settings)
    model = model or _make_chat_model(settings)

    recent_turns = []
    if session_id:
        session_store = session_store or LocalSessionStore(settings)
        recent_turns = session_store.recent_history(session_id, limit=3)
    history = format_recent_history(recent_turns)
    retrieval_question, input_language = prepare_retrieval_question(
        question,
        history=history,
        model=model,
    )

    agent = ResearchCoordinatorAgent(model=model)
    tools = ResearchTools(store, settings)
    if direct:
        decision = AgentDecision(
            intent="evidence",
            selected_tool="rag_fusion_search",
            reason="--direct bypasses agent routing",
            paper_id=paper_id,
        )
    else:
        decision = agent.decide(
            retrieval_question,
            history=history,
            paper_id=paper_id,
        )

    first = tools.execute(
        decision.selected_tool,
        retrieval_question,
        history=history,
        query_count=query_count,
        per_query_k=per_query_k,
        top_n=top_k,
        paper_id=decision.paper_id,
        model=model,
    )
    tool_calls = 1
    review = (
        AgentReview(needs_retry=False, reason="--direct skips agent evidence review")
        if direct
        else agent.review(retrieval_question, first)
    )
    all_ranked_results = list(first.fusion.ranked_results)
    all_queries = list(first.fusion.queries)

    if (
        not direct
        and review.needs_retry
        and tool_calls < ResearchCoordinatorAgent.MAX_TOOL_CALLS
    ):
        retry = tools.execute(
            "rag_fusion_search",
            review.retry_query or retrieval_question,
            history=history,
            query_count=query_count,
            per_query_k=per_query_k,
            top_n=top_k,
            paper_id=decision.paper_id,
            model=model,
        )
        tool_calls += 1
        for query, hits in retry.fusion.ranked_results:
            if query not in {existing for existing, _ in all_ranked_results}:
                all_ranked_results.append((query, hits))
                all_queries.append(query)

    final_fusion = trace_fusion_ranking(
        all_ranked_results,
        rrf_k=60,
        top_n=top_k,
        diversify_by_paper=decision.intent == "survey" and decision.paper_id is None,
        phase="final_after_optional_retry",
    )
    evidence = final_fusion.selected
    if not evidence:
        raise ValueError(
            "No evidence chunks were found after at most two retrieval calls."
        )
    context, selected_evidence = assemble_context(
        evidence,
        max_chars=max_context_chars,
    )
    if not selected_evidence:
        raise ValueError("Context budget excluded all evidence chunks.")

    answer_chain = (QA_PROMPT | model | StrOutputParser()).with_config(
        {
            "run_name": "evidence_grounded_answer",
            "tags": ["myrag-paper", "qa", "grounded-answer"],
            "metadata": {
                "intent": decision.intent,
                "selected_tool": decision.selected_tool,
                "direct": direct,
                "session_id": session_id or "",
            },
        }
    )
    try:
        answer = answer_chain.invoke(
            {
                "question": question,
                "answer_language": (
                    "Chinese" if input_language == "Chinese"
                    else "the same language as the original user question"
                ),
                "history": history,
                "context": context,
            }
        ).strip()
        answer = normalize_answer_citations(answer, selected_evidence)
    except Exception as exc:
        raise RuntimeError(
            "Generative QA failed. Check the LLM endpoint, API key, model name, "
            f"and LangSmith trace. Original error: {exc}"
        ) from exc

    result = QAResult(
        answer=answer,
        retrieval_question=retrieval_question,
        input_language=input_language,
        queries=all_queries,
        evidence=selected_evidence,
        decision=decision,
        review=review,
        tool_calls=tool_calls,
        direct=direct,
        session_id=session_id,
    )
    if session_id:
        assert session_store is not None
        session_store.append_turn(
            session_id,
            question=question,
            queries=all_queries,
            chunk_ids=[item.chunk_id for item in selected_evidence],
            answer=answer,
        )
    return result


def answer_question(question: str, **kwargs: Any) -> str:
    """Compatibility wrapper returning only the final answer string."""
    return run_question_workflow(question, **kwargs).answer
