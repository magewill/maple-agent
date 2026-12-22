from __future__ import annotations

import pytest
from pydantic import ValidationError

from maple.rag import config as config_module
from maple.rag.config import (
    RagSettings,
    load_rag_settings,
    require_env,
)
from maple.rag.errors import RagConfigurationError


def test_rag_settings_model_validation_and_freeze() -> None:
    settings = RagSettings(backend_id=" Memory ", embedding_dimension=8)
    assert settings.backend_id == "memory"
    assert settings.embedding_dimension == 8

    defaults = RagSettings(backend_id="memory")
    assert defaults.embedding_dimension is None

    with pytest.raises(ValidationError):
        RagSettings(backend_id=" ")
    with pytest.raises(ValidationError):
        RagSettings(backend_id="memory", embedding_dimension=0)
    with pytest.raises(ValidationError):
        settings.backend_id = "other"  # type: ignore[misc]


def test_load_rag_settings_reads_and_normalizes_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_BACKEND", " Memory ")
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSION", " 128 ")
    settings = load_rag_settings()
    assert settings.backend_id == "memory"
    assert settings.embedding_dimension == 128


def test_load_rag_settings_allows_missing_or_blank_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_BACKEND", "memory")
    monkeypatch.delenv("RAG_EMBEDDING_DIMENSION", raising=False)
    assert load_rag_settings().embedding_dimension is None

    monkeypatch.setenv("RAG_EMBEDDING_DIMENSION", "   ")
    assert load_rag_settings().embedding_dimension is None


def test_load_rag_settings_missing_backend_fails_naming_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_BACKEND", raising=False)
    with pytest.raises(RagConfigurationError) as exc_info:
        load_rag_settings()
    assert "RAG_BACKEND" in str(exc_info.value)


def test_load_rag_settings_blank_backend_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_BACKEND", "   ")
    with pytest.raises(RagConfigurationError) as exc_info:
        load_rag_settings()
    assert "RAG_BACKEND" in str(exc_info.value)


@pytest.mark.parametrize("raw", ["abc", "0", "-3", "1.5"])
def test_load_rag_settings_invalid_dimension_fails_without_value_leak(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("RAG_BACKEND", "memory")
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSION", raw)
    with pytest.raises(RagConfigurationError) as exc_info:
        load_rag_settings()
    message = str(exc_info.value)
    assert "RAG_EMBEDDING_DIMENSION" in message
    assert raw not in message


def test_require_env_returns_trimmed_value_or_names_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_TEST_VAR", " value ")
    assert require_env("RAG_TEST_VAR") == "value"

    monkeypatch.delenv("RAG_TEST_VAR", raising=False)
    with pytest.raises(RagConfigurationError) as exc_info:
        require_env("RAG_TEST_VAR")
    assert "RAG_TEST_VAR" in str(exc_info.value)

    monkeypatch.setenv("RAG_TEST_VAR", "   ")
    with pytest.raises(RagConfigurationError) as exc_info:
        require_env("RAG_TEST_VAR")
    assert "RAG_TEST_VAR" in str(exc_info.value)


def test_load_rag_settings_invokes_dotenv_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[None] = []

    def _record_load() -> None:
        calls.append(None)

    monkeypatch.setattr(config_module, "load_env", _record_load)
    monkeypatch.setenv("RAG_BACKEND", "memory")
    _ = load_rag_settings()
    assert calls == [None]
