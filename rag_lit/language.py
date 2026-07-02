from __future__ import annotations

import re
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


_CHINESE_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

TRANSLATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Translate the user's Chinese research question into one standalone "
            "English academic retrieval question. Use recent conversation only to "
            "resolve references such as 'this paper', 'that method', or 'the second "
            "one'. Preserve paper titles, model names, dataset names, acronyms, "
            "equations, identifiers, and technical terms. Do not answer the question. "
            "Return only the English retrieval question with no label or explanation.",
        ),
        (
            "human",
            "Recent conversation:\n{history}\n\n"
            "Original Chinese question:\n{question}",
        ),
    ]
)


def contains_chinese(text: str) -> bool:
    return bool(_CHINESE_PATTERN.search(text))


def prepare_retrieval_question(
    question: str,
    *,
    history: str,
    model: Any,
) -> tuple[str, str]:
    """Return ``(retrieval_question, input_language)``."""
    original = question.strip()
    if not original:
        raise ValueError("Question cannot be empty.")
    if not contains_chinese(original):
        return original, "non-Chinese"

    chain = (TRANSLATION_PROMPT | model | StrOutputParser()).with_config(
        {
            "run_name": "translate_question_to_english",
            "tags": ["myrag-paper", "translation", "retrieval-query"],
            "metadata": {"source_language": "Chinese", "target_language": "English"},
        }
    )
    try:
        translated = chain.invoke(
            {
                "question": original,
                "history": history or "(none)",
            }
        ).strip()
    except Exception as exc:
        raise RuntimeError(
            "Chinese question translation failed; retrieval was not started. "
            f"Original error: {exc}"
        ) from exc

    translated = re.sub(
        r"^```(?:english)?\s*|\s*```$",
        "",
        translated,
        flags=re.IGNORECASE,
    ).strip(" \t\r\n\"'")
    if not translated:
        raise RuntimeError(
            "Chinese question translation returned an empty retrieval question."
        )
    return translated, "Chinese"
