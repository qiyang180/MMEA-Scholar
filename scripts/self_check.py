"""Offline smoke test: no model API calls and no persistent project data."""

from __future__ import annotations

import compileall
import gc
import math
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf
import chromadb
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import rag_lit.retrieve as retrieve_module
from rag_lit.agent import ResearchCoordinatorAgent, ResearchTools
from rag_lit.chunker import ChunkingConfig, chunk_paper
from rag_lit.cli import build_parser
from rag_lit.config import Settings
from rag_lit.fusion import (
    FusionRanking,
    _fusion_trace_outputs,
    _query_trace_outputs,
    generate_search_queries,
    parse_generated_queries,
    reciprocal_rank_fusion,
    select_paper_diverse_evidence,
)
from rag_lit.ingest import ingest_pdf
from rag_lit.language import contains_chinese, prepare_retrieval_question
from rag_lit.paper_card import heuristic_paper_card
from rag_lit.pdf_parser import _guess_title, parse_pdf
from rag_lit.qa import (
    assemble_context,
    normalize_answer_citations,
    run_question_workflow,
)
from rag_lit.session import LocalSessionStore, validate_session_id
from rag_lit.vector_store import LiteratureVectorStore, SearchHit


class _FakeEmbeddingClient:
    terms = (
        "entity",
        "alignment",
        "visual",
        "missing",
        "ranking",
        "distillation",
        "agent",
        "graph",
    )

    @classmethod
    def _vector(cls, text: str) -> list[float]:
        words = re.findall(r"[a-z]+", text.lower())
        vector = [float(words.count(term)) for term in cls.terms]
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def _make_pdf(path: Path) -> None:
    document = pymupdf.open()
    page_one = document.new_page()
    page_one.insert_textbox(
        pymupdf.Rect(60, 60, 540, 780),
        """Robust Multimodal Entity Alignment with Missing Visual Modality
Abstract
Multimodal entity alignment links equivalent entities across knowledge graphs.
We propose ranking distillation to address missing visual modality.
1 Introduction
Visual features improve entity alignment, but images are often unavailable.
2 Related Work
Prior graph alignment methods combine structural and visual representations.
3 Method
Our method transfers a ranking distribution from a multimodal teacher to a
student and uses graph contrastive learning for robust entity representations.
3.1 Ranking Distillation
The student minimizes divergence between teacher and student candidate rankings.
""",
        fontsize=10,
    )
    page_two = document.new_page()
    page_two.insert_textbox(
        pymupdf.Rect(60, 60, 540, 780),
        """Additional candidate-ranking analysis confirms that the student preserves
teacher preferences when visual entity images are unavailable.
4 Experiments
We evaluate on DBP15K and FB15K-DB15K under different missing-image ratios.
4.1 Ablation
Removing ranking distillation reduces entity alignment accuracy.
5 Conclusion
The approach improves robust multimodal entity alignment. Future work will
consider missing text and visual modalities together.
""",
        fontsize=10,
    )
    document.save(path)
    document.close()


def main() -> int:
    assert compileall.compile_dir(PROJECT_ROOT / "rag_lit", quiet=1)
    assert compileall.compile_dir(PROJECT_ROOT / "scripts", quiet=1)
    assert _guess_title(
        "Findings of the Association for Computational Linguistics: "
        "EMNLP 2024, pages 2637–2654\n"
        "November 12-16, 2024 ©2024 Association for Computational Linguistics\n"
        "MM-ChatAlign: A Novel Multimodal Reasoning Framework based on\n"
        "Large Language Models for Entity Alignment\n"
        "Example Author\nExample Institute\n",
        "",
    ) == (
        "MM-ChatAlign: A Novel Multimodal Reasoning Framework based on "
        "Large Language Models for Entity Alignment"
    )
    parser = build_parser()
    parser.parse_args(["detail", "--query", "ranking distillation"])
    ask_args = parser.parse_args(
        [
            "ask",
            "--question",
            "compare methods",
            "--session-id",
            "demo",
            "--query-count",
            "3",
            "--per-query-k",
            "5",
            "--top-k",
            "6",
            "--debug",
        ]
    )
    assert ask_args.session_id == "demo" and ask_args.debug

    parsed_queries = parse_generated_queries(
        "1. ranking distillation mechanism\n"
        "- ranking distillation mechanism\n"
        "2) missing visual modality experiments",
        3,
    )
    assert parsed_queries == [
        "ranking distillation mechanism",
        "missing visual modality experiments",
    ]
    failing_model = RunnableLambda(
        lambda _: (_ for _ in ()).throw(RuntimeError("offline failure"))
    )
    assert generate_search_queries(
        "original question",
        query_count=3,
        model=failing_model,
    ) == ["original question"]
    assert contains_chinese("比较两篇论文")
    assert not contains_chinese("Compare two papers")
    translation_model = RunnableLambda(
        lambda _: AIMessage(content="How do the two papers differ?")
    )
    translated_question, detected_language = prepare_retrieval_question(
        "这两篇论文有什么区别？",
        history="(none)",
        model=translation_model,
    )
    assert translated_question == "How do the two papers differ?"
    assert detected_language == "Chinese"
    unchanged_question, detected_language = prepare_retrieval_question(
        "How do the two papers differ?",
        history="(none)",
        model=failing_model,
    )
    assert unchanged_question == "How do the two papers differ?"
    assert detected_language == "non-Chinese"

    hit_a = SearchHit(
        id="a",
        document="Text: A",
        metadata={
            "chunk_id": "a",
            "paper_id": "p1",
            "title": "Paper One",
            "section": "Method",
            "subsection": "",
            "page": 1,
            "text": "A",
        },
        distance=0.1,
    )
    hit_b = SearchHit(
        id="b",
        document="Text: B",
        metadata={
            "chunk_id": "b",
            "paper_id": "p1",
            "title": "Paper One",
            "section": "Method",
            "subsection": "",
            "page": 2,
            "text": "B",
        },
        distance=0.2,
    )
    hit_c = SearchHit(
        id="c",
        document="Text: C",
        metadata={
            "chunk_id": "c",
            "paper_id": "p2",
            "title": "Paper Two",
            "section": "Experiments",
            "subsection": "",
            "page": 3,
            "text": "C",
        },
        distance=0.3,
    )
    fused_unit = reciprocal_rank_fusion(
        [
            ("q1", [hit_a, hit_b]),
            ("q2", [hit_c, hit_a]),
        ],
        k=60,
    )
    assert fused_unit[0].chunk_id == "a"
    assert fused_unit[0].query_hit_count == 2
    assert fused_unit[0].ranks == {"q1": 1, "q2": 2}
    diverse = select_paper_diverse_evidence(fused_unit, top_n=2)
    assert {item.hit.metadata["paper_id"] for item in diverse} == {"p1", "p2"}
    query_trace = _query_trace_outputs([hit_a, hit_b])
    assert query_trace["hit_count"] == 2
    assert query_trace["hits"][0]["rank"] == 1
    assert "text" not in query_trace["hits"][0]
    fusion_trace = _fusion_trace_outputs(
        FusionRanking(ranked=fused_unit, selected=diverse)
    )
    assert fusion_trace["candidate_count"] == len(fused_unit)
    assert fusion_trace["selected_chunk_ids"] == [
        item.chunk_id for item in diverse
    ]
    context, context_items = assemble_context(
        [fused_unit[0], fused_unit[0], fused_unit[1]],
        max_chars=500,
    )
    assert len(context_items) == len({item.chunk_id for item in context_items})
    assert "[a | Method | p.1]" in context
    assert len(context) <= 500
    assert normalize_answer_citations(
        "Claim [[a | guessed section | p.1-2]].",
        [fused_unit[0]],
    ) == "Claim [a | Method | p.1]."

    with tempfile.TemporaryDirectory(
        prefix=".rag_lit_selfcheck_",
        dir=PROJECT_ROOT,
    ) as temp_name:
        temp_dir = Path(temp_name)
        pdf_path = temp_dir / "sample.pdf"
        _make_pdf(pdf_path)
        paper = parse_pdf(pdf_path)
        chunks = chunk_paper(
            paper,
            ChunkingConfig(
                regular_tokens=20,
                method_tokens=20,
                experiment_tokens=20,
                overlap_tokens=5,
                minimum_tokens=5,
            ),
        )
        card = heuristic_paper_card(paper)
        assert paper.title
        assert paper.abstract
        assert any(section.section == "Method" for section in paper.sections)
        assert chunks
        assert any(
            chunk.section == "Method" and chunk.page == 2 for chunk in chunks
        )
        assert all(chunk.parent_id.startswith(paper.paper_id) for chunk in chunks)

        settings = Settings(data_dir=temp_dir / "data")
        ingest_result = ingest_pdf(
            pdf_path,
            use_llm=False,
            card_only=True,
            settings=settings,
        )
        assert Path(str(ingest_result["parsed_path"])).exists()
        assert Path(str(ingest_result["paper_card_path"])).exists()

        store = LiteratureVectorStore(
            settings,
            embedder=_FakeEmbeddingClient(),
            client=chromadb.EphemeralClient(),
        )
        try:
            store.upsert_paper(card)
            store.upsert_chunks(chunks)
            assert store.counts() == (1, len(chunks))
            if len(chunks) > 1:
                store.upsert_chunks(chunks[:-1])
                assert store.counts() == (1, len(chunks) - 1)
            assert store.search_papers("missing visual entity alignment", 3)
            assert store.search_chunks("ranking distillation", 3)
            filtered = store.search_chunks(
                "ranking distillation",
                10,
                paper_id=paper.paper_id,
            )
            assert filtered and all(
                hit.metadata["paper_id"] == paper.paper_id for hit in filtered
            )

            def fake_llm_response(prompt_value):
                prompt_text = prompt_value.to_string()
                if "Translate the user's Chinese research question" in prompt_text:
                    return AIMessage(
                        content="How does the method handle missing visual modality?"
                    )
                if "constrained research retrieval coordinator" in prompt_text:
                    return AIMessage(
                        content=(
                            '{"intent":"detail","selected_tool":'
                            '"search_method_details","reason":"method question",'
                            '"paper_id":null,"needs_retry":false}'
                        )
                    )
                if "Judge only whether" in prompt_text:
                    return AIMessage(
                        content=(
                            '{"needs_retry":true,"reason":"broaden once",'
                            '"retry_query":"ranking distillation missing modality"}'
                        )
                    )
                if "Generate 2 complementary" in prompt_text:
                    return AIMessage(
                        content=(
                            "1. ranking distillation mechanism\n"
                            "2. missing visual modality experiments"
                        )
                    )
                if "Required answer language: Chinese" in prompt_text:
                    return AIMessage(
                        content=(
                            "该方法通过排序蒸馏传递候选偏好"
                            f"[{chunks[0].chunk_id} | {chunks[0].section} | "
                            f"p.{chunks[0].page}]。"
                        )
                    )
                return AIMessage(
                    content=(
                        "Ranking distillation transfers candidate preferences "
                        f"[{chunks[0].chunk_id} | {chunks[0].section} | "
                        f"p.{chunks[0].page}]."
                    )
                )

            fake_model = RunnableLambda(fake_llm_response)
            sessions = LocalSessionStore(settings)
            agent_result = run_question_workflow(
                "How does the method train with missing visual modality?",
                settings=settings,
                store=store,
                model=fake_model,
                session_store=sessions,
                session_id="mmea-demo",
                query_count=2,
                per_query_k=3,
                top_k=4,
            )
            assert isinstance(agent_result.answer, str)
            assert agent_result.decision.selected_tool == "search_method_details"
            assert agent_result.tool_calls == ResearchCoordinatorAgent.MAX_TOOL_CALLS
            assert agent_result.queries[0].startswith("How does")
            assert sessions.recent_history("mmea-demo", 3)[-1].chunk_ids

            direct_result = run_question_workflow(
                "How does ranking distillation work?",
                settings=settings,
                store=store,
                model=fake_model,
                direct=True,
                query_count=2,
                per_query_k=3,
                top_k=3,
            )
            assert direct_result.direct and direct_result.tool_calls == 1
            assert "--direct" in direct_result.decision.reason

            chinese_result = run_question_workflow(
                "该方法如何处理视觉模态缺失？",
                settings=settings,
                store=store,
                model=fake_model,
                direct=True,
                query_count=2,
                per_query_k=3,
                top_k=3,
            )
            assert chinese_result.input_language == "Chinese"
            assert chinese_result.retrieval_question == (
                "How does the method handle missing visual modality?"
            )
            assert contains_chinese(chinese_result.answer)
            assert all(
                not contains_chinese(query)
                for query in chinese_result.queries
            )

            tools = ResearchTools(store, settings)
            try:
                tools.execute(
                    "not_allowed",  # type: ignore[arg-type]
                    "question",
                    history="",
                    query_count=0,
                    per_query_k=1,
                    top_n=1,
                    paper_id=None,
                    model=None,
                )
                raise AssertionError("disallowed tool was accepted")
            except ValueError:
                pass

            assert validate_session_id("safe-session_1") == "safe-session_1"
            try:
                validate_session_id("../escape")
                raise AssertionError("unsafe session id was accepted")
            except ValueError:
                pass

            original_store = retrieve_module.LiteratureVectorStore
            retrieve_module.LiteratureVectorStore = lambda settings: store
            try:
                related = retrieve_module.related_papers(
                    "missing visual entity alignment", settings=settings
                )
                details = retrieve_module.method_detail(
                    "ranking distillation", settings=settings
                )
                survey = retrieve_module.survey_search(
                    "visual modality", settings=settings
                )
            finally:
                retrieve_module.LiteratureVectorStore = original_store
            assert related and related[0]["paper_id"] == paper.paper_id
            assert details and details[0]["chunk_id"]
            assert survey and survey[0]["both_levels"]
        finally:
            store.client._system.stop()
            del store
            gc.collect()

    print("self-check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
