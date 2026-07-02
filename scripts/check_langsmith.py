"""Send one metadata-only trace to verify the configured LangSmith project."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import traceable

from rag_lit.config import get_settings


def main() -> int:
    settings = get_settings()
    if not settings.langsmith_tracing:
        raise RuntimeError("LANGSMITH_TRACING is not enabled in .env.")

    @traceable(
        name="langsmith_smoke_test",
        run_type="chain",
        project_name=settings.langsmith_project,
        tags=["myrag-paper", "smoke-test"],
        process_inputs=lambda _: {"check": "metadata-only"},
        process_outputs=lambda output: output or {"status": "error"},
    )
    def smoke_test() -> dict[str, str]:
        return {"status": "ok"}

    result = smoke_test()
    wait_for_all_tracers()
    print(
        f"LangSmith trace sent: project={settings.langsmith_project}, "
        f"status={result['status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

