from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rag_lit.config import get_settings
from rag_lit.ingest import ingest_pdf
from rag_lit.qa import run_question_workflow
from rag_lit.retrieve import (
    method_detail,
    query_from_card,
    related_papers,
    survey_search,
)


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _print_related(results: list[dict[str, Any]]) -> None:
    if not results:
        print("No indexed papers found.")
        return
    for index, item in enumerate(results, 1):
        print(
            f"\n[{index}] {item['title']}\n"
            f"paper_id: {item['paper_id']}\n"
            f"score: {item['similarity']:.4f} "
            f"(paper: {item['paper_similarity']:.4f})\n"
            f"reason: {item['matched_reason']}"
        )
        for evidence in item["top_evidence_chunks"]:
            location = f"{evidence['section']}"
            if evidence["subsection"]:
                location += f" / {evidence['subsection']}"
            print(
                f"  - {evidence['chunk_id']} | {location} | "
                f"page {evidence['page']} | score {evidence['similarity']:.4f}\n"
                f"    {evidence['text']}"
            )


def _print_detail(results: list[dict[str, Any]]) -> None:
    if not results:
        print("No matching chunks found.")
        return
    for index, item in enumerate(results, 1):
        location = item["section"]
        if item["subsection"]:
            location += f" / {item['subsection']}"
        print(
            f"\n[{index}] {item['title']}\n"
            f"paper_id: {item['paper_id']}\n"
            f"chunk_id: {item['chunk_id']}\n"
            f"location: {location}, page {item['page']}\n"
            f"score: {item['similarity']:.4f}\n"
            f"{item['text']}"
        )


def _print_survey(results: list[dict[str, Any]]) -> None:
    if not results:
        print("No indexed papers found.")
        return
    for index, item in enumerate(results, 1):
        levels = "paper + chunk" if item["both_levels"] else (
            "paper" if item["paper_hit"] else "chunk"
        )
        print(
            f"\n[{index}] {item['title']}\n"
            f"paper_id: {item['paper_id']}\n"
            f"score: {item['similarity']:.4f} | matched: {levels}"
        )
        for evidence in item["evidence"]:
            print(
                f"  - {evidence['section']} | {evidence['chunk_id']} | "
                f"page {evidence['page']}\n    {evidence['text']}"
            )


def run_ingest(args: argparse.Namespace) -> int:
    result = ingest_pdf(
        args.pdf,
        paper_card_path=args.paper_card,
        use_llm=not args.no_llm,
        card_only=args.card_only,
        refresh_card=args.refresh_card,
    )
    _print_json(result)
    if args.card_only:
        print(
            "\nCard-only mode: edit the generated paper_card JSON, then run again "
            "with --paper-card <path> to build both indexes."
        )
    return 0


def run_related(args: argparse.Namespace) -> int:
    query = query_from_card(args.paper_card) if args.paper_card else args.query
    results = related_papers(query, top_k=args.top_k)
    _print_json(results) if args.json else _print_related(results)
    return 0


def run_detail(args: argparse.Namespace) -> int:
    results = method_detail(
        args.query,
        top_k=args.top_k,
        paper_id=args.paper_id,
    )
    _print_json(results) if args.json else _print_detail(results)
    return 0


def run_survey(args: argparse.Namespace) -> int:
    results = survey_search(args.query, top_k=args.top_k)
    _print_json(results) if args.json else _print_survey(results)
    return 0


def run_ask(args: argparse.Namespace) -> int:
    result = run_question_workflow(
        args.question,
        top_k=args.top_k,
        per_query_k=args.per_query_k,
        query_count=args.query_count,
        max_context_chars=args.max_context_chars,
        paper_id=args.paper_id,
        session_id=args.session_id,
        direct=args.direct,
    )
    if args.debug:
        settings = get_settings()
        debug = {
            "original_question": args.question,
            "langsmith": {
                "enabled": settings.langsmith_tracing,
                "project": settings.langsmith_project,
            },
            **result.debug_dict(),
        }
        print(json.dumps(debug, ensure_ascii=False, indent=2))
        print("\n--- answer ---")
    print(result.answer)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-lit",
        description="Local two-level RAG for personal English research papers.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Parse and index a PDF.")
    ingest_parser.add_argument("--pdf", required=True, type=Path)
    ingest_parser.add_argument(
        "--paper-card",
        type=Path,
        help="Use an edited paper_card JSON instead of generating one.",
    )
    ingest_parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Generate an editable heuristic card without calling the chat model.",
    )
    ingest_parser.add_argument(
        "--card-only",
        action="store_true",
        help="Save parsed/card JSON but do not call embeddings or update Chroma.",
    )
    ingest_parser.add_argument(
        "--refresh-card",
        action="store_true",
        help="Regenerate an existing card. By default manual edits are preserved.",
    )
    ingest_parser.set_defaults(handler=run_ingest)

    related_parser = subparsers.add_parser(
        "related", help="Find related indexed papers."
    )
    related_input = related_parser.add_mutually_exclusive_group(required=True)
    related_input.add_argument("--query")
    related_input.add_argument("--paper-card", type=Path)
    related_parser.add_argument("--top-k", type=int, default=10)
    related_parser.add_argument("--json", action="store_true")
    related_parser.set_defaults(handler=run_related)

    detail_parser = subparsers.add_parser(
        "detail", help="Search concrete method details in chunks."
    )
    detail_parser.add_argument("--query", required=True)
    detail_parser.add_argument("--paper-id")
    detail_parser.add_argument("--top-k", type=int, default=10)
    detail_parser.add_argument("--json", action="store_true")
    detail_parser.set_defaults(handler=run_detail)

    survey_parser = subparsers.add_parser(
        "survey", help="Search paper and chunk levels together."
    )
    survey_parser.add_argument("--query", required=True)
    survey_parser.add_argument("--top-k", type=int, default=10)
    survey_parser.add_argument("--json", action="store_true")
    survey_parser.set_defaults(handler=run_survey)

    ask_parser = subparsers.add_parser(
        "ask", help="Retrieve evidence and generate an answer with the LLM."
    )
    ask_parser.add_argument("--question", required=True)
    ask_parser.add_argument("--paper-id")
    ask_parser.add_argument("--session-id")
    ask_parser.add_argument("--query-count", type=int, default=3)
    ask_parser.add_argument("--per-query-k", type=int, default=5)
    ask_parser.add_argument("--top-k", type=int, default=6)
    ask_parser.add_argument("--max-context-chars", type=int, default=12000)
    ask_parser.add_argument("--direct", action="store_true")
    ask_parser.add_argument("--debug", action="store_true")
    ask_parser.set_defaults(handler=run_ask)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Research PDFs commonly contain Unicode math and punctuation. Windows can
    # otherwise inherit a GBK console encoding and fail while printing results.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
