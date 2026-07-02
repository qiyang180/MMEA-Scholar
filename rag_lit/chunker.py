from __future__ import annotations

import re
import hashlib
from collections import Counter
from dataclasses import dataclass

from rag_lit.schemas import PaperChunk, ParsedPaper, ParsedSection


@dataclass(frozen=True)
class ChunkingConfig:
    regular_tokens: int = 650
    method_tokens: int = 550
    experiment_tokens: int = 750
    overlap_tokens: int = 100
    minimum_tokens: int = 80


class ApproximateTokenCounter:
    """Replace this class with a model tokenizer without changing chunking code."""

    _token_pattern = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def count(self, text: str) -> int:
        return len(self._token_pattern.findall(text))

    def tail(self, text: str, token_count: int) -> str:
        matches = list(self._token_pattern.finditer(text))
        if len(matches) <= token_count:
            return text
        return text[matches[-token_count].start() :]

    def hard_split(self, text: str, token_count: int) -> list[str]:
        matches = list(self._token_pattern.finditer(text))
        if len(matches) <= token_count:
            return [text.strip()]
        parts: list[str] = []
        for start in range(0, len(matches), token_count):
            end = min(start + token_count, len(matches))
            char_start = matches[start].start()
            char_end = matches[end - 1].end()
            parts.append(text[char_start:char_end].strip())
        return parts


def _target_size(section: str, config: ChunkingConfig) -> int:
    if section == "Method":
        return config.method_tokens
    if section in {"Experiments", "Ablation Study", "Analysis"}:
        return config.experiment_tokens
    return config.regular_tokens


def _split_units(
    text: str,
    target: int,
    counter: ApproximateTokenCounter,
) -> list[str]:
    paragraphs = [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]
    if len(paragraphs) <= 1:
        paragraphs = [
            re.sub(r"\s+", " ", line).strip()
            for line in text.splitlines()
            if line.strip()
        ]
    units: list[str] = []
    for paragraph in paragraphs:
        if counter.count(paragraph) <= target:
            units.append(paragraph)
            continue
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", paragraph)
        for sentence in sentences:
            if counter.count(sentence) <= target:
                units.append(sentence)
            else:
                units.extend(counter.hard_split(sentence, target))
    return units


def _chunk_section(
    section: ParsedSection,
    config: ChunkingConfig,
    counter: ApproximateTokenCounter,
) -> list[str]:
    target = _target_size(section.section, config)
    units = _split_units(section.text, target, counter)
    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip()
        if current and counter.count(candidate) > target:
            chunks.append(current.strip())
            overlap = counter.tail(current, config.overlap_tokens)
            current = f"{overlap}\n\n{unit}".strip()
            if counter.count(current) > target + config.overlap_tokens:
                chunks.extend(counter.hard_split(current, target))
                current = ""
        else:
            current = candidate
    if current:
        if chunks and counter.count(current) < config.minimum_tokens:
            chunks[-1] = f"{chunks[-1]}\n\n{current}".strip()
        else:
            chunks.append(current.strip())
    return chunks


def _normalized_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _locate_chunk_page(
    text: str,
    paper: ParsedPaper,
    section: ParsedSection,
) -> int:
    """Locate the page where a chunk starts using normalized text matching."""
    candidates = [
        page
        for page in paper.pages
        if section.start_page <= page.page <= section.end_page
    ]
    if not candidates:
        return section.start_page

    chunk_words = _normalized_words(text)
    if not chunk_words:
        return section.start_page
    anchor = " ".join(chunk_words[: min(16, len(chunk_words))])
    page_words = {
        page.page: _normalized_words(page.text)
        for page in candidates
    }
    for page in candidates:
        if anchor in " ".join(page_words[page.page]):
            return page.page

    # Line wrapping and de-hyphenation can prevent exact matching. In that case,
    # choose the page with the largest weighted token overlap near chunk start.
    chunk_counts = Counter(chunk_words[:160])
    best_page = section.start_page
    best_score = -1
    for page in candidates:
        page_counts = Counter(page_words[page.page])
        score = sum(
            min(count, page_counts.get(word, 0))
            for word, count in chunk_counts.items()
        )
        if score > best_score:
            best_page = page.page
            best_score = score
    return best_page


def _parent_id(paper_id: str, section: str, subsection: str) -> str:
    hierarchy = f"{paper_id}\n{section.strip()}\n{subsection.strip()}"
    suffix = hashlib.sha1(hierarchy.encode("utf-8")).hexdigest()[:10]
    return f"{paper_id}_parent_{suffix}"


def chunk_paper(
    paper: ParsedPaper,
    config: ChunkingConfig | None = None,
    counter: ApproximateTokenCounter | None = None,
) -> list[PaperChunk]:
    config = config or ChunkingConfig()
    counter = counter or ApproximateTokenCounter()
    chunks: list[PaperChunk] = []
    chunk_index = 0
    for section in paper.sections:
        if section.section == "References":
            continue
        for text in _chunk_section(section, config, counter):
            chunk_id = f"{paper.paper_id}_chunk_{chunk_index:04d}"
            page = _locate_chunk_page(text, paper, section)
            chunks.append(
                PaperChunk(
                    chunk_id=chunk_id,
                    parent_id=_parent_id(
                        paper.paper_id,
                        section.section,
                        section.subsection,
                    ),
                    paper_id=paper.paper_id,
                    title=paper.title,
                    section=section.section,
                    subsection=section.subsection,
                    page=page,
                    chunk_index=chunk_index,
                    text=text,
                )
            )
            chunk_index += 1
    return chunks
