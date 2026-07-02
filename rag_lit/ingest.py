from __future__ import annotations

from pathlib import Path

from rag_lit.chunker import chunk_paper
from rag_lit.config import Settings, get_settings
from rag_lit.paper_card import generate_paper_card
from rag_lit.pdf_parser import parse_pdf
from rag_lit.schemas import PaperCard, ParsedArtifact
from rag_lit.vector_store import LiteratureVectorStore


def ingest_pdf(
    pdf_path: str | Path,
    paper_card_path: str | Path | None = None,
    *,
    use_llm: bool = True,
    card_only: bool = False,
    refresh_card: bool = False,
    settings: Settings | None = None,
) -> dict[str, object]:
    settings = settings or get_settings()
    settings.ensure_data_dirs()

    paper = parse_pdf(pdf_path)
    chunks = chunk_paper(paper)
    parsed_path = settings.parsed_dir / f"{paper.paper_id}.json"
    ParsedArtifact(paper=paper, chunks=chunks).save_json(parsed_path)

    target_card_path = settings.paper_cards_dir / f"{paper.paper_id}.json"
    source = "existing"
    if paper_card_path:
        card = PaperCard.load_json(paper_card_path)
        if card.paper_id != paper.paper_id:
            raise ValueError(
                f"paper_card paper_id '{card.paper_id}' does not match parsed PDF "
                f"paper_id '{paper.paper_id}'."
            )
        card.pdf_path = paper.pdf_path
        card.title = card.title or paper.title
        source = "provided"
    elif target_card_path.exists() and not refresh_card:
        card = PaperCard.load_json(target_card_path)
        source = "existing"
    else:
        card, source = generate_paper_card(paper, settings, use_llm=use_llm)
    card.save_json(target_card_path)

    indexed = False
    counts = (0, 0)
    if not card_only:
        store = LiteratureVectorStore(settings)
        store.upsert_paper(card)
        store.upsert_chunks(chunks)
        counts = store.counts()
        indexed = True

    return {
        "paper_id": paper.paper_id,
        "title": card.title,
        "pages": len(paper.pages),
        "sections": len(paper.sections),
        "chunks": len(chunks),
        "card_source": source,
        "parsed_path": str(parsed_path),
        "paper_card_path": str(target_card_path),
        "indexed": indexed,
        "paper_count": counts[0],
        "chunk_count": counts[1],
    }

