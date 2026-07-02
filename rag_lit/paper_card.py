from __future__ import annotations

import re
from collections import Counter

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from rag_lit.config import Settings, get_settings
from rag_lit.schemas import PaperCard, ParsedPaper


class _ExtractedCard(BaseModel):
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    abstract: str = ""
    keywords: list[str] = Field(default_factory=list)
    task: str = ""
    problem: str = ""
    introduction_summary: str = ""
    method_summary: str = ""
    datasets: list[str] = Field(default_factory=list)
    main_contribution: str = ""
    limitations: str = ""


DOMAIN_TERMS = (
    "multimodal entity alignment",
    "multi-modal entity alignment",
    "knowledge graph entity alignment",
    "entity alignment",
    "missing modality",
    "visual modality",
    "ranking distillation",
    "knowledge distillation",
    "contrastive learning",
    "graph neural network",
    "large language model",
    "multi-agent",
    "modality fusion",
)

DATASET_PATTERN = re.compile(
    r"\b(?:DBP15K|DWY100K|FB15K-DB15K|FB15K-YAGO15K|OpenEA|MMKG|"
    r"ICEWS(?:05-15|14)?|WK3l-\d+k|DBpedia|Wikidata|YAGO)\b",
    re.IGNORECASE,
)


def _section_text(paper: ParsedPaper, *names: str, limit: int = 5000) -> str:
    text = "\n\n".join(
        section.text for section in paper.sections if section.section in names
    )
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", clean)
        if sentence.strip()
    ]


def _pick_sentence(text: str, terms: tuple[str, ...]) -> str:
    for sentence in _sentences(text):
        if any(term in sentence.lower() for term in terms):
            return sentence
    sentences = _sentences(text)
    return sentences[0] if sentences else ""


def _keywords(text: str) -> list[str]:
    lower = text.lower()
    found = [term for term in DOMAIN_TERMS if term in lower]
    if len(found) >= 5:
        return found[:10]
    words = re.findall(r"\b[a-z][a-z-]{3,}\b", lower)
    stop = {
        "that",
        "this",
        "with",
        "from",
        "have",
        "which",
        "their",
        "using",
        "based",
        "paper",
        "propose",
        "method",
        "results",
        "knowledge",
    }
    frequent = [word for word, _ in Counter(words).most_common(30) if word not in stop]
    return (found + [word for word in frequent if word not in found])[:10]


def heuristic_paper_card(paper: ParsedPaper) -> PaperCard:
    abstract = paper.abstract or _section_text(paper, "Abstract", limit=4000)
    introduction = _section_text(paper, "Introduction", limit=3500)
    method = _section_text(paper, "Method", limit=4500)
    conclusion = _section_text(paper, "Conclusion", "Analysis", limit=2500)
    evidence = "\n".join((abstract, introduction, method, conclusion))
    datasets = sorted({match.group(0) for match in DATASET_PATTERN.finditer(evidence)})
    return PaperCard(
        paper_id=paper.paper_id,
        title=paper.title,
        authors=paper.authors,
        year=paper.year,
        venue=paper.venue,
        abstract=abstract,
        keywords=_keywords(evidence),
        task=_pick_sentence(
            abstract or introduction,
            ("task", "aim", "focus", "entity alignment", "we study"),
        ),
        problem=_pick_sentence(
            abstract or introduction,
            ("challenge", "problem", "however", "lack", "missing", "limitation"),
        ),
        introduction_summary=introduction[:2000],
        method_summary=method[:2500],
        datasets=datasets,
        main_contribution=_pick_sentence(
            abstract or conclusion,
            ("we propose", "we present", "contribution", "introduce", "develop"),
        ),
        limitations=_pick_sentence(
            conclusion,
            ("limitation", "future work", "however", "remain"),
        ),
        pdf_path=paper.pdf_path,
    )


def _llm_source(paper: ParsedPaper) -> str:
    selected = []
    for name, limit in (
        ("Abstract", 5000),
        ("Introduction", 10000),
        ("Method", 16000),
        ("Experiments", 7000),
        ("Ablation Study", 5000),
        ("Analysis", 4000),
        ("Conclusion", 4000),
    ):
        text = _section_text(paper, name, limit=limit)
        if text:
            selected.append(f"## {name}\n{text}")
    return "\n\n".join(selected)[:48000]


def generate_paper_card(
    paper: ParsedPaper,
    settings: Settings | None = None,
    use_llm: bool = True,
) -> tuple[PaperCard, str]:
    """Return a card and its source: ``llm`` or ``heuristic``."""
    settings = settings or get_settings()
    fallback = heuristic_paper_card(paper)
    if not use_llm or not settings.llm_configured:
        return fallback, "heuristic"

    parser = PydanticOutputParser(pydantic_object=_ExtractedCard)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You build precise structured cards for English research papers. "
                "Use only evidence in the supplied paper text. Do not invent missing "
                "metadata, datasets, results, or limitations. Empty values are valid.\n"
                "{format_instructions}",
            ),
            (
                "human",
                "Known metadata:\n"
                "title={title}\nauthors={authors}\nyear={year}\nvenue={venue}\n\n"
                "Selected paper sections:\n{paper_text}",
            ),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    model = ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=0,
        max_retries=2,
    )
    chain = (prompt | model | parser).with_config(
        {
            "run_name": "paper_card_extraction",
            "tags": ["myrag-paper", "ingest", "metadata-extraction"],
            "metadata": {"paper_id": paper.paper_id},
        }
    )
    try:
        extracted = chain.invoke(
            {
                "title": paper.title,
                "authors": ", ".join(paper.authors),
                "year": paper.year or "",
                "venue": paper.venue,
                "paper_text": _llm_source(paper),
            }
        )
    except Exception as exc:
        raise RuntimeError(
            "LLM paper-card extraction failed. Re-run with --no-llm to create "
            f"an editable heuristic card. Original error: {exc}"
        ) from exc

    values = extracted.model_dump()
    values.update(paper_id=paper.paper_id, pdf_path=paper.pdf_path)
    # The parser's title is deterministic source metadata. Do not let the LLM
    # replace it with a conference header or another prominent first-page line.
    values["title"] = paper.title
    return PaperCard.model_validate(values), "llm"
