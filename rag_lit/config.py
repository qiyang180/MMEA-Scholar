from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _configure_langsmith_aliases() -> None:
    """Keep current LANGSMITH_* config compatible with older LangSmith clients."""
    aliases = {
        "LANGSMITH_TRACING_V2": "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2": "LANGSMITH_TRACING",
        "LANGCHAIN_ENDPOINT": "LANGSMITH_ENDPOINT",
        "LANGCHAIN_API_KEY": "LANGSMITH_API_KEY",
        "LANGCHAIN_PROJECT": "LANGSMITH_PROJECT",
    }
    for target, source in aliases.items():
        if source in os.environ:
            os.environ.setdefault(target, os.environ[source])


_configure_langsmith_aliases()


def _first_env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return default


def _optional_int(name: str) -> int | None:
    value = os.getenv(name, "").strip()
    return int(value) if value else None


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = Path(
        _first_env("RAG_DATA_DIR", default=str(PROJECT_ROOT / "data"))
    ).expanduser()
    embedding_base_url: str = _first_env(
        "EMBEDDING_BASE_URL", "QWEN_BASE_URL", "OPENAI_BASE_URL"
    )
    embedding_api_key: str = _first_env(
        "EMBEDDING_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"
    )
    embedding_model: str = _first_env(
        "EMBEDDING_MODEL", "QWEN_EMBED_MODEL", default="text-embedding-v4"
    )
    embedding_dimensions: int | None = _optional_int("EMBEDDING_DIMENSIONS")
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "20"))
    llm_base_url: str = _first_env(
        "LLM_BASE_URL", "DEEPSEEK_BASE_URL", "OPENAI_BASE_URL"
    )
    llm_api_key: str = _first_env(
        "LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"
    )
    llm_model: str = _first_env(
        "LLM_MODEL", "DEEPSEEK_CHAT_MODEL", "OPENAI_CHAT_MODEL"
    )
    langsmith_tracing: bool = _first_env(
        "LANGSMITH_TRACING", default="false"
    ).lower() in {"1", "true", "yes", "on"}
    langsmith_project: str = _first_env(
        "LANGSMITH_PROJECT", default="myrag-paper"
    )

    @property
    def papers_dir(self) -> Path:
        return self.data_dir / "papers"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def paper_cards_dir(self) -> Path:
        return self.data_dir / "paper_cards"

    @property
    def chroma_dir(self) -> Path:
        configured = _first_env("CHROMA_DIR")
        return Path(configured).expanduser() if configured else self.data_dir / "chroma"

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)

    @property
    def embedding_configured(self) -> bool:
        return bool(
            self.embedding_base_url
            and self.embedding_api_key
            and self.embedding_model
        )

    def ensure_data_dirs(self) -> None:
        for path in (
            self.papers_dir,
            self.parsed_dir,
            self.paper_cards_dir,
            self.chroma_dir,
            self.sessions_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings()
