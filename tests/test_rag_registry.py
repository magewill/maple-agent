from __future__ import annotations

from collections.abc import Sequence

import pytest

from maple.rag.backends.memory import MemoryRagBackend
from maple.rag.config import RagSettings
from maple.rag.contracts import (
    BackendCapabilities,
    CollectionInfo,
    DocumentRecord,
    RetrievalMode,
    RetrievalRequest,
)
from maple.rag.errors import (
    RagConfigurationError,
    RagMissingDependencyError,
)
from maple.rag.factory import create_backend, create_builtin_registry
from maple.rag.registry import BackendRegistry
from maple.rag.service import RagService


class _NamedMemoryBackend(MemoryRagBackend):
    def __init__(self, backend_id: str) -> None:
        super().__init__(default_dimension=4)
        self._named_id = backend_id

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities.model_copy(
            update={"backend_id": self._named_id}
        )


def test_registry_register_lookup_ids_and_validation() -> None:
    registry = BackendRegistry()
    assert registry.ids() == []

    def _loader(settings: RagSettings) -> MemoryRagBackend:
        return MemoryRagBackend()

    registry.register(" Fake ", _loader)
    registry.register("alpha", _loader)
    assert registry.ids() == ["alpha", "fake"]
    assert registry.get("FAKE") is _loader

    with pytest.raises(RagConfigurationError):
        registry.register("fake", _loader)
    with pytest.raises(RagConfigurationError):
        registry.register("  ", _loader)
    with pytest.raises(RagConfigurationError):
        registry.get("  ")
    with pytest.raises(RagConfigurationError) as exc_info:
        registry.get("missing")
    message = str(exc_info.value)
    assert "missing" in message
    assert "alpha" in message and "fake" in message


def test_registry_loader_is_lazy_until_create() -> None:
    registry = BackendRegistry()
    calls: list[str] = []

    def _loader(settings: RagSettings) -> _NamedMemoryBackend:
        calls.append(settings.backend_id)
        return _NamedMemoryBackend(settings.backend_id)

    registry.register("fake", _loader)
    _ = registry.ids()
    _ = registry.get("fake")
    assert calls == []

    backend = registry.create(RagSettings(backend_id="fake"))
    assert calls == ["fake"]
    assert backend.capabilities.backend_id == "fake"


def test_registry_maps_import_errors_to_missing_dependency() -> None:
    registry = BackendRegistry()

    def _broken(settings: RagSettings) -> MemoryRagBackend:
        raise ModuleNotFoundError(
            "No module named 'qdrant_client'", name="qdrant_client"
        )

    registry.register("broken", _broken)
    with pytest.raises(RagMissingDependencyError) as exc_info:
        registry.create(RagSettings(backend_id="broken"))
    message = str(exc_info.value)
    assert "broken" in message
    assert "qdrant_client" in message
    assert exc_info.value.category.value == "missing_dependency"


def test_registry_generic_loader_error_does_not_leak_message() -> None:
    registry = BackendRegistry()

    def _exploding(settings: RagSettings) -> MemoryRagBackend:
        raise RuntimeError("SECRET-CONNECTION-STRING")

    registry.register("exploding", _exploding)
    with pytest.raises(RagConfigurationError) as exc_info:
        registry.create(RagSettings(backend_id="exploding"))
    message = str(exc_info.value)
    assert "exploding" in message
    assert "RuntimeError" in message
    assert "SECRET-CONNECTION-STRING" not in message


def test_registry_rejects_capability_backend_id_mismatch() -> None:
    registry = BackendRegistry()
    registry.register(
        "fake", lambda settings: _NamedMemoryBackend("other")
    )
    with pytest.raises(RagConfigurationError) as exc_info:
        registry.create(RagSettings(backend_id="fake"))
    message = str(exc_info.value)
    assert "fake" in message and "other" in message


def test_factory_builtin_memory_lazy_selection() -> None:
    registry = create_builtin_registry()
    assert registry.ids() == ["memory"]

    backend = create_backend(RagSettings(backend_id="memory"))
    assert isinstance(backend, MemoryRagBackend)
    assert backend.capabilities.backend_id == "memory"


def test_factory_custom_registry_and_unselected_missing_dependency_isolated() -> None:
    registry = BackendRegistry()
    registry.register(
        "fake", lambda settings: _NamedMemoryBackend(settings.backend_id)
    )

    def _unused_missing_dependency(settings: RagSettings) -> MemoryRagBackend:
        raise ModuleNotFoundError(
            "No module named 'missing_sdk'", name="missing_sdk"
        )

    registry.register("unused", _unused_missing_dependency)

    backend = create_backend(RagSettings(backend_id="fake"), registry=registry)
    assert backend.capabilities.backend_id == "fake"

    with pytest.raises(RagConfigurationError) as exc_info:
        create_backend(RagSettings(backend_id="unknown"), registry=registry)
    message = str(exc_info.value)
    assert "unknown" in message
    assert "fake" in message and "unused" in message


def test_service_from_settings_assembles_backend_and_dimension() -> None:
    service = RagService.from_settings(RagSettings(backend_id="memory"))
    assert isinstance(service, RagService)
    assert service.capabilities.backend_id == "memory"

    service.ensure_collection("c", dimension=4)
    service.upsert(
        "c",
        [
            DocumentRecord(
                id="a", content="apple", vector=[1.0, 0.0, 0.0, 0.0]
            )
        ],
    )
    result = service.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=1,
        )
    )
    assert result.items[0].id == "a"


def test_service_from_settings_uses_env_and_registry_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_BACKEND", "fake")
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSION", "4")
    registry = BackendRegistry()
    registry.register(
        "fake", lambda settings: _NamedMemoryBackend(settings.backend_id)
    )

    service = RagService.from_settings(registry=registry)
    assert service.capabilities.backend_id == "fake"
    info = service.ensure_collection("c")
    assert info.dimension == 4


def test_service_from_settings_fails_fast_on_bad_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_BACKEND", raising=False)
    with pytest.raises(RagConfigurationError) as exc_info:
        RagService.from_settings()
    assert "RAG_BACKEND" in str(exc_info.value)

    monkeypatch.setenv("RAG_BACKEND", "missing")
    with pytest.raises(RagConfigurationError) as exc_info:
        RagService.from_settings()
    message = str(exc_info.value)
    assert "missing" in message
    assert "memory" in message
