from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from rag_lit.schemas import PageText, ParsedPaper, ParsedSection


SECTION_ALIASES = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "related work": "Related Work",
    "background": "Related Work",
    "preliminaries": "Related Work",
    "method": "Method",
    "methods": "Method",
    "methodology": "Method",
    "approach": "Method",
    "proposed method": "Method",
    "model": "Method",
    "experiments": "Experiments",
    "experiment": "Experiments",
    "experimental results": "Experiments",
    "evaluation": "Experiments",
    "ablation": "Ablation Study",
    "ablation study": "Ablation Study",
    "ablation studies": "Ablation Study",
    "analysis": "Analysis",
    "discussion": "Analysis",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "conclusion and future work": "Conclusion",
    "appendix": "Appendix",
    "supplementary material": "Appendix",
    "references": "References",
}

_NUMBER_PREFIX = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*)|(?:[IVXLC]+))[\.\)]?\s+", re.IGNORECASE
)
_YEAR = re.compile(r"\b(19|20)\d{2}\b")


@dataclass
class _SectionBuffer:
    section: str
    subsection: str
    start_page: int
    lines: list[str] = field(default_factory=list)
    end_page: int = 1

    def append(self, line: str, page: int) -> None:
        self.lines.append(line)
        self.end_page = page

    def to_model(self) -> ParsedSection | None:
        text = "\n".join(self.lines).strip()
        if not text:
            return None
        return ParsedSection(
            section=self.section,
            subsection=self.subsection,
            start_page=self.start_page,
            end_page=self.end_page,
            text=text,
        )


def make_paper_id(pdf_path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(pdf_path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _clean_heading(line: str) -> str:
    cleaned = _NUMBER_PREFIX.sub("", line.strip())
    return re.sub(r"\s+", " ", cleaned).strip(" .:-").lower()


def _canonical_section(line: str) -> str | None:
    if len(line) > 100 or len(line.split()) > 14:
        return None
    cleaned = _clean_heading(line)
    if cleaned in SECTION_ALIASES:
        return SECTION_ALIASES[cleaned]
    for alias, canonical in SECTION_ALIASES.items():
        if cleaned.startswith(f"{alias}:"):
            return canonical
    return None


def _subsection_heading(line: str) -> str | None:
    if len(line) > 100 or len(line.split()) > 14:
        return None
    match = re.match(r"^\s*\d+\.\d+(?:\.\d+)*[\.\)]?\s+(.+?)\s*$", line)
    return match.group(1).strip() if match else None


def _guess_title(first_page: str, metadata_title: str) -> str:
    if metadata_title and metadata_title.lower() not in {"untitled", "none"}:
        return re.sub(r"\s+", " ", metadata_title).strip()
    lines = [re.sub(r"\s+", " ", line).strip() for line in first_page.splitlines()]
    candidates: list[str] = []
    for line in lines[:15]:
        lower = line.lower()
        if not line or lower in SECTION_ALIASES or lower.startswith(("arxiv:", "doi:")):
            continue
        if (
            re.search(r"\bpages?\s+\d+\s*[–—-]\s*\d+\b", lower)
            or lower.startswith(
                (
                    "findings of the association for computational linguistics",
                    "proceedings of the ",
                )
            )
            or re.search(r"©\s*\d{4}|copyright", lower)
            or re.match(
                r"^(?:january|february|march|april|may|june|july|august|"
                r"september|october|november|december)\b.*\b\d{4}\b",
                lower,
            )
        ):
            continue
        if re.search(r"\b(university|institute|laboratory|@)\b", lower):
            if candidates:
                break
            continue
        if len(line) < 8:
            continue
        candidates.append(line)
        ends_with_connector = bool(
            re.search(
                r"\b(?:a|an|and|as|at|based|by|for|from|in|of|on|the|to|"
                r"toward|towards|via|with)\s*$",
                lower,
            )
        )
        if (
            len(" ".join(candidates)) >= 45
            and not ends_with_connector
        ) or len(candidates) == 3:
            break
    return " ".join(candidates) if candidates else "Untitled paper"


def _guess_authors(metadata_author: str) -> list[str]:
    if not metadata_author:
        return []
    return [
        author.strip()
        for author in re.split(r"[;,]", metadata_author)
        if author.strip()
    ]


def _guess_abstract(sections: list[ParsedSection], pages: list[PageText]) -> str:
    abstract_parts = [
        section.text for section in sections if section.section == "Abstract"
    ]
    if abstract_parts:
        return "\n".join(abstract_parts).strip()
    first_text = "\n".join(page.text for page in pages[:2])
    match = re.search(
        r"\bAbstract\b\s*[:—-]?\s*(.+?)(?=\n\s*(?:1[\.\s]+)?Introduction\b)",
        first_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""


def parse_pdf(pdf_path: str | Path) -> ParsedPaper:
    path = Path(pdf_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path}")

    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise RuntimeError(f"Could not open PDF '{path}': {exc}") from exc
    if document.page_count == 0:
        document.close()
        raise ValueError(f"PDF has no pages: {path}")

    try:
        metadata = document.metadata or {}
        pages = [
            PageText(page=index + 1, text=page.get_text("text").strip())
            for index, page in enumerate(document)
        ]
    finally:
        document.close()

    if not any(page.text for page in pages):
        raise ValueError(
            "No selectable text was found in the PDF. "
            "This MVP does not run OCR; use an OCR tool first."
        )

    sections: list[ParsedSection] = []
    current = _SectionBuffer("Front Matter", "", 1)
    for page in pages:
        for raw_line in page.text.splitlines():
            line = raw_line.strip()
            if not line:
                current.append("", page.page)
                continue
            canonical = _canonical_section(line)
            if canonical:
                completed = current.to_model()
                if completed:
                    sections.append(completed)
                current = _SectionBuffer(canonical, "", page.page, end_page=page.page)
                continue
            subsection = _subsection_heading(line)
            if subsection and current.section not in {"Front Matter", "Abstract"}:
                completed = current.to_model()
                if completed:
                    sections.append(completed)
                current = _SectionBuffer(
                    current.section,
                    subsection,
                    page.page,
                    end_page=page.page,
                )
                continue
            current.append(line, page.page)
    completed = current.to_model()
    if completed:
        sections.append(completed)

    first_page = pages[0].text
    year_match = _YEAR.search(first_page)
    title = _guess_title(first_page, str(metadata.get("title", "")).strip())
    return ParsedPaper(
        paper_id=make_paper_id(path),
        title=title,
        authors=_guess_authors(str(metadata.get("author", ""))),
        year=int(year_match.group()) if year_match else None,
        venue=str(metadata.get("subject", "")).strip(),
        abstract=_guess_abstract(sections, pages),
        pdf_path=str(path),
        pages=pages,
        sections=sections,
    )
