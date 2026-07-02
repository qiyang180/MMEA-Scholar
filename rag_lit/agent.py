from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable
from pydantic import BaseModel, Field

from rag_lit.config import Settings, get_settings
from rag_lit.fusion import FusionResult, rag_fusion_search
from rag_lit.schemas import PaperCard
from rag_lit.vector_store import LiteratureVectorStore


ToolName = Literal[
    "search_related_papers",
    "search_method_details",
    "search_survey_evidence",
    "rag_fusion_search",
]


class AgentDecision(BaseModel):
    intent: Literal["related", "detail", "survey", "evidence"]
    selected_tool: ToolName
    reason: str = Field(max_length=300)
    paper_id: str | None = None
    needs_retry: bool = False


class AgentReview(BaseModel):
    needs_retry: bool = False
    reason: str = Field(max_length=300)
    retry_query: str = ""


@dataclass
class ToolResult:
    tool_name: str
    fusion: FusionResult
    summary: dict[str, Any]


def _tool_trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        key: inputs.get(key)
        for key in (
            "tool_name",
            "question",
            "query_count",
            "per_query_k",
            "top_n",
            "paper_id",
        )
    }


def _tool_trace_outputs(output: ToolResult | None) -> dict[str, Any]:
    if output is None:
        return {"status": "error"}
    return {
        "tool_name": output.tool_name,
        "queries": output.fusion.queries,
        "chunk_ids": [item.chunk_id for item in output.fusion.evidence],
    }


DECISION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a constrained research retrieval coordinator. Select exactly one "
            "read-only internal tool. related=discover similar papers; detail=method, "
            "objective, implementation, experiment detail; survey=cross-paper compare "
            "or topic overview; evidence=general evidence QA. Never answer the paper "
            "question yourself.\n{format_instructions}",
        ),
        (
            "human",
            "Recent conversation:\n{history}\n\nQuestion: {question}\n"
            "Optional paper scope: {paper_id}",
        ),
    ]
)

REVIEW_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Judge only whether the structured retrieval summary contains enough "
            "evidence to attempt the user's question. Request at most one retry, only "
            "when evidence is clearly absent or off-topic. Do not answer the question.\n"
            "{format_instructions}",
        ),
        (
            "human",
            "Question: {question}\nRetrieval summary:\n{summary}",
        ),
    ]
)


class ResearchTools:
    ALLOWED_TOOLS = {
        "search_related_papers",
        "search_method_details",
        "search_survey_evidence",
        "rag_fusion_search",
        "get_paper_card",
    }

    def __init__(
        self,
        store: LiteratureVectorStore,
        settings: Settings | None = None,
    ):
        self.store = store
        self.settings = settings or get_settings()

    def get_paper_card(self, paper_id: str) -> dict[str, Any]:
        if "get_paper_card" not in self.ALLOWED_TOOLS:
            raise RuntimeError("Tool is not allowed.")
        path = self.settings.paper_cards_dir / f"{paper_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Paper card not found: {paper_id}")
        return PaperCard.load_json(path).model_dump()

    @traceable(
        name="research_retrieval_tool",
        run_type="tool",
        tags=["myrag-paper", "agent", "read-only-tool"],
        process_inputs=_tool_trace_inputs,
        process_outputs=_tool_trace_outputs,
    )
    def execute(
        self,
        tool_name: ToolName,
        question: str,
        *,
        history: str,
        query_count: int,
        per_query_k: int,
        top_n: int,
        paper_id: str | None,
        model: Any | None,
    ) -> ToolResult:
        if tool_name not in self.ALLOWED_TOOLS:
            raise ValueError(f"Agent attempted disallowed tool: {tool_name}")

        paper_candidates: list[dict[str, Any]] = []
        if tool_name in {"search_related_papers", "search_survey_evidence"}:
            paper_candidates = [
                {
                    "paper_id": hit.metadata.get("paper_id", hit.id),
                    "title": hit.metadata.get("title", ""),
                    "similarity": round(hit.similarity, 4),
                }
                for hit in self.store.search_papers(question, top_k=5)
            ]

        fusion = rag_fusion_search(
            self.store,
            question,
            history=history,
            query_count=query_count,
            per_query_k=per_query_k,
            top_n=top_n,
            paper_id=paper_id,
            model=model,
            diversify_by_paper=tool_name == "search_survey_evidence",
        )
        summary = {
            "paper_candidates": paper_candidates,
            "queries": fusion.queries,
            "evidence": [item.debug_dict() for item in fusion.evidence],
        }
        return ToolResult(tool_name=tool_name, fusion=fusion, summary=summary)


class ResearchCoordinatorAgent:
    MAX_TOOL_CALLS = 2

    def __init__(self, model: Any | None = None):
        self.model = model

    @staticmethod
    def _heuristic_decision(
        question: str,
        paper_id: str | None,
        reason: str = "deterministic fallback routing",
    ) -> AgentDecision:
        lower = question.lower()
        if any(term in lower for term in ("related paper", "similar paper", "相关论文")):
            return AgentDecision(
                intent="related",
                selected_tool="search_related_papers",
                reason=reason,
                paper_id=paper_id,
            )
        if any(
            term in lower
            for term in (
                "compare",
                "survey",
                "which papers",
                "across papers",
                "综述",
                "比较",
                "哪些论文",
            )
        ):
            return AgentDecision(
                intent="survey",
                selected_tool="search_survey_evidence",
                reason=reason,
                paper_id=paper_id,
            )
        if any(
            term in lower
            for term in (
                "method",
                "objective",
                "loss",
                "training",
                "ablation",
                "方法",
                "训练",
                "损失",
                "消融",
            )
        ):
            return AgentDecision(
                intent="detail",
                selected_tool="search_method_details",
                reason=reason,
                paper_id=paper_id,
            )
        return AgentDecision(
            intent="evidence",
            selected_tool="rag_fusion_search",
            reason=reason,
            paper_id=paper_id,
        )

    def decide(
        self,
        question: str,
        *,
        history: str,
        paper_id: str | None,
    ) -> AgentDecision:
        if self.model is None:
            return self._heuristic_decision(question, paper_id)
        parser = PydanticOutputParser(pydantic_object=AgentDecision)
        chain = (
            DECISION_PROMPT.partial(format_instructions=parser.get_format_instructions())
            | self.model
            | parser
        ).with_config(
            {
                "run_name": "research_coordinator_decision",
                "tags": ["myrag-paper", "agent", "routing"],
            }
        )
        try:
            decision = chain.invoke(
                {
                    "question": question,
                    "history": history,
                    "paper_id": paper_id or "(none)",
                }
            )
            # Only a caller-provided, already validated scope may constrain retrieval.
            decision.paper_id = paper_id
            return decision
        except Exception:
            return self._heuristic_decision(
                question,
                paper_id,
                reason="agent parse failed; defaulted to safe deterministic routing",
            )

    def review(
        self,
        question: str,
        result: ToolResult,
    ) -> AgentReview:
        if not result.fusion.evidence:
            return AgentReview(
                needs_retry=True,
                reason="no evidence chunks were retrieved",
                retry_query=question,
            )
        if self.model is None:
            return AgentReview(
                needs_retry=False,
                reason="evidence is available; deterministic review accepted it",
            )
        parser = PydanticOutputParser(pydantic_object=AgentReview)
        chain = (
            REVIEW_PROMPT.partial(format_instructions=parser.get_format_instructions())
            | self.model
            | parser
        ).with_config(
            {
                "run_name": "research_coordinator_evidence_review",
                "tags": ["myrag-paper", "agent", "evidence-review"],
            }
        )
        try:
            review = chain.invoke(
                {"question": question, "summary": result.summary}
            )
            if review.needs_retry and not review.retry_query.strip():
                review.retry_query = question
            return review
        except Exception:
            return AgentReview(
                needs_retry=False,
                reason="review parse failed; retained available evidence",
            )
