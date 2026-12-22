from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离本地 .env 与外部服务凭据，确保单测不依赖真实环境。"""
    monkeypatch.setattr("maple.llm.config.load_env", lambda: None)
    monkeypatch.setattr("maple.llm.tracing.load_env", lambda: None)
    monkeypatch.setattr("maple.llm.mcp.config.load_env", lambda: None)
    monkeypatch.setattr("maple.rag.config.load_env", lambda: None)
    for key in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_TIMEOUT_SECONDS",
        "LLM_MAX_ITERATIONS",
        "LLM_HISTORY_MAX_MESSAGES",
        "LLM_TOOL_TIMEOUT_SECONDS",
        "LLM_TRACE_CONTENT",
        "MCP_SERVERS",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "RAG_BACKEND",
        "RAG_EMBEDDING_DIMENSION",
    ):
        monkeypatch.delenv(key, raising=False)
