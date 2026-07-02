from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class PageText(BaseModel):
    page: int = Field(ge=1)
    text: str


class ParsedSection(BaseModel):
    section: str
    subsection: str = ""
    start_page: int = Field(ge=1)
    end_page: int = Field(ge=1)
    text: str


class ParsedPaper(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    abstract: str = ""
    pdf_path: str
    pages: list[PageText]
    sections: list[ParsedSection]


class PaperCard(BaseModel):
    paper_id: str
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
    pdf_path: str

    @field_validator("authors", "keywords", "datasets", mode="before")
    @classmethod
    def normalize_string_lists(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    def paper_level_text(self) -> str:
        fields = (
            ("Title", self.title),
            ("Abstract", self.abstract),
            ("Keywords", ", ".join(self.keywords)),
            ("Task", self.task),
            ("Problem", self.problem),
            ("Introduction Summary", self.introduction_summary),
            ("Method Summary", self.method_summary),
            ("Datasets", ", ".join(self.datasets)),
            ("Main Contribution", self.main_contribution),
            ("Limitations", self.limitations),
        )
        return "\n".join(f"{label}: {value}" for label, value in fields)

    @classmethod
    def load_json(cls, path: str | Path) -> "PaperCard":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def save_json(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            self.model_dump_json(indent=2),
            encoding="utf-8",
        )


class PaperChunk(BaseModel):
    chunk_id: str
    parent_id: str
    paper_id: str
    title: str
    section: str
    subsection: str = ""
    page: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str

    def embedding_text(self) -> str:
        return (
            f"Paper Title: {self.title}\n"
            f"Section: {self.section}\n"
            f"Subsection: {self.subsection}\n"
            f"Text: {self.text}"
        )


class ParsedArtifact(BaseModel):
    paper: ParsedPaper
    chunks: list[PaperChunk]

    def save_json(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.model_dump_json(indent=2), encoding="utf-8")
