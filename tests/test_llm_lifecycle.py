from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

import pytest

from maple.llm.agent import AgentService
from maple.llm.client import LLMClient
from maple.llm.contracts import ChatRequest
from maple.llm.testing import ScriptedChatModel, make_ai_message


def _model(text: str = "ok") -> ScriptedChatModel:
    return ScriptedChatModel(responses=[make_ai_message(text)])


def test_agent_service_context_manager_and_close_delegate_to_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import maple.llm.tracing as tracing_module

    calls: list[str] = []
    monkeypatch.setattr(
        tracing_module, "flush_tracing", lambda: calls.append("flush")
    )
    service = AgentService(system_prompt="sys", llm=_model())
    with service:
        assert service.run(ChatRequest(prompt="hi")).content == "ok"
        assert calls == []
    assert calls == ["flush"]
    service.close()
    assert calls == ["flush", "flush"]

    with pytest.raises(RuntimeError):
        with AgentService(system_prompt="sys", llm=_model()):
            raise RuntimeError("boom")
    assert len(calls) == 3


def test_agent_service_async_context_manager_flushes_in_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import maple.llm.tracing as tracing_module

    calls: list[int] = []
    monkeypatch.setattr(
        tracing_module,
        "flush_tracing",
        lambda: calls.append(threading.get_ident()),
    )
    model = _model("async ok")

    async def _scenario() -> Any:
        loop_thread = threading.get_ident()
        async with AgentService(system_prompt="sys", llm=model) as service:
            response = await service.arun(ChatRequest(prompt="hi"))
        return response, loop_thread

    response, loop_thread = asyncio.run(_scenario())
    assert response.content == "async ok"
    assert calls and calls[0] != loop_thread


def test_async_context_manager_exception_path_still_flushes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import maple.llm.tracing as tracing_module

    calls: list[str] = []
    monkeypatch.setattr(
        tracing_module, "flush_tracing", lambda: calls.append("flush")
    )

    async def _scenario() -> None:
        async with AgentService(system_prompt="sys", llm=_model()):
            raise ValueError("async boom")

    with pytest.raises(ValueError, match="async boom"):
        asyncio.run(_scenario())
    assert calls == ["flush"]


def test_llm_client_context_managers_and_close_delegate_to_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import maple.llm.tracing as tracing_module

    calls: list[str] = []
    monkeypatch.setattr(
        tracing_module, "flush_tracing", lambda: calls.append("flush")
    )
    client = LLMClient(llm=_model())
    with client:
        assert client.chat(ChatRequest(prompt="hi")).content == "ok"
        assert calls == []
    assert calls == ["flush"]
    client.close()
    assert calls == ["flush", "flush"]

    async def _scenario() -> None:
        async with LLMClient(llm=_model()):
            pass

    asyncio.run(_scenario())
    assert calls == ["flush", "flush", "flush"]


def test_close_skips_flush_when_instance_tracing_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import maple.llm.tracing as tracing_module

    calls: list[str] = []
    monkeypatch.setattr(
        tracing_module, "flush_tracing", lambda: calls.append("flush")
    )
    with AgentService(system_prompt="sys", llm=_model(), enable_tracing=False):
        pass
    with LLMClient(llm=_model(), enable_tracing=False):
        pass
    assert calls == []


def test_close_failure_does_not_override_original_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import maple.llm.tracing as tracing_module

    def _broken_flush() -> None:
        raise RuntimeError("flush failed")

    monkeypatch.setattr(tracing_module, "flush_tracing", _broken_flush)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError, match="original failure"):
            with LLMClient(llm=_model()):
                raise ValueError("original failure")
    assert "original failure" not in caplog.text
    assert "RuntimeError" in caplog.text

    with pytest.raises(RuntimeError, match="flush failed"):
        with AgentService(system_prompt="sys", llm=_model()):
            pass
