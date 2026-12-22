from __future__ import annotations

import socket

import pytest

from maple.rag.backends.memory import MemoryRagBackend
from maple.rag.config import RagSettings
from maple.rag.contracts import BackendCapabilities, CollectionInfo
from maple.rag.conformance import ConformanceReport, run_conformance
from maple.rag.registry import BackendRegistry
from maple.rag.service import RagService

REQUIRED_CHECKS = [
    "capabilities_valid",
    "collection_lifecycle",
    "missing_collection_error",
    "empty_retrieval",
    "upsert_idempotent",
    "retrieval_modes_and_scores",
    "metadata_filter_eq",
    "declared_filter_operators",
    "delete_by_ids_idempotent",
    "filter_delete_if_supported",
    "scores_and_order_invariants",
]


class _NamedMemoryBackend(MemoryRagBackend):
    def __init__(self, backend_id: str) -> None:
        super().__init__(default_dimension=4)
        self._named_id = backend_id

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities.model_copy(
            update={"backend_id": self._named_id}
        )


class _BrokenBackend(MemoryRagBackend):
    def ensure_collection(
        self, collection: str, dimension: int | None = None
    ) -> CollectionInfo:
        raise RuntimeError("boom")


def test_conformance_memory_backend_passes_all_checks() -> None:
    backend = MemoryRagBackend()
    report = run_conformance(lambda: backend, backend_id="memory")
    assert isinstance(report, ConformanceReport)
    assert report.passed is True
    assert report.failed_names == []
    assert [result.name for result in report.results] == REQUIRED_CHECKS
    for result in report.results:
        assert result.passed is True
        assert result.message
        assert result.name in REQUIRED_CHECKS
    assert backend.list_collections() == []


def test_conformance_report_properties() -> None:
    empty = ConformanceReport()
    assert empty.passed is False
    assert empty.failed_names == []


def test_conformance_per_check_failure_isolation() -> None:
    backend = _BrokenBackend()
    report = run_conformance(lambda: backend, backend_id="memory")
    assert report.passed is False
    assert report.failed_names
    assert [result.name for result in report.results] == REQUIRED_CHECKS
    assert "collection_lifecycle" in report.failed_names
    assert all(result.message for result in report.results)


def test_conformance_factory_failure_returns_failed_report() -> None:
    def _broken_factory() -> MemoryRagBackend:
        raise RuntimeError("SECRET-FACTORY")

    report = run_conformance(_broken_factory)
    assert report.passed is False
    assert report.failed_names == ["backend_factory"]
    assert len(report.results) == 1
    assert "RuntimeError" in report.results[0].message
    assert "SECRET-FACTORY" not in report.results[0].message


def test_conformance_is_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("conformance must not access the network")

    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "socket", _blocked)
    report = run_conformance(lambda: MemoryRagBackend(), backend_id="memory")
    assert report.passed is True


def test_new_adapter_can_be_registered_without_touching_service_or_contracts() -> None:
    registry = BackendRegistry()
    registry.register(
        "custom", lambda settings: _NamedMemoryBackend(settings.backend_id)
    )
    settings = RagSettings(backend_id="custom")
    service = RagService.from_settings(settings, registry=registry)
    assert service.capabilities.backend_id == "custom"
    service.ensure_collection("c", dimension=4)

    report = run_conformance(
        lambda: _NamedMemoryBackend("custom"), backend_id="custom"
    )
    assert report.passed is True
    assert [result.name for result in report.results] == REQUIRED_CHECKS
