from __future__ import annotations

import os
from pathlib import Path

import pytest

import maple
import maple.llm
import maple.rag
from maple.llm import config as llm_config
from maple.rag import config as rag_config

# conftest 的 autouse fixture 将各配置模块的 load_env 替换为空操作；
# 在测试收集阶段保留真实实现，用于验证 .env 路径解析行为。
_REAL_LLM_LOAD_ENV = llm_config.load_env
_REAL_RAG_LOAD_ENV = rag_config.load_env


def _write_text(path: Path, content: str) -> None:
    _ = path.write_text(content, encoding="utf-8")


def test_llm_load_env_prefers_repository_root_when_pyproject_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _write_text(repo_root / "pyproject.toml", "[project]\n")
    _write_text(repo_root / ".env", "MAPLE_TEST_ENV_MARKER=from_repo\n")
    consumer_dir = tmp_path / "consumer"
    consumer_dir.mkdir()
    _write_text(
        consumer_dir / ".env",
        "MAPLE_TEST_ENV_MARKER=from_cwd\nMAPLE_TEST_ENV_CWD_ONLY=1\n",
    )
    monkeypatch.chdir(consumer_dir)
    monkeypatch.setattr(llm_config, "PROJECT_ROOT", repo_root)
    monkeypatch.setattr(llm_config, "load_env", _REAL_LLM_LOAD_ENV)
    monkeypatch.delenv("MAPLE_TEST_ENV_MARKER", raising=False)
    monkeypatch.delenv("MAPLE_TEST_ENV_CWD_ONLY", raising=False)
    try:
        llm_config.load_env()
        assert os.environ.get("MAPLE_TEST_ENV_MARKER") == "from_repo"
        assert "MAPLE_TEST_ENV_CWD_ONLY" not in os.environ
    finally:
        os.environ.pop("MAPLE_TEST_ENV_MARKER", None)
        os.environ.pop("MAPLE_TEST_ENV_CWD_ONLY", None)


def test_llm_load_env_walks_up_from_cwd_for_wheel_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_parent = tmp_path / "lib"
    install_parent.mkdir()
    consumer_dir = tmp_path / "consumer"
    nested_dir = consumer_dir / "src" / "app"
    nested_dir.mkdir(parents=True)
    _write_text(consumer_dir / ".env", "MAPLE_TEST_ENV_MARKER=from_consumer\n")
    monkeypatch.chdir(nested_dir)
    monkeypatch.setattr(llm_config, "PROJECT_ROOT", install_parent)
    monkeypatch.setattr(llm_config, "load_env", _REAL_LLM_LOAD_ENV)
    monkeypatch.delenv("MAPLE_TEST_ENV_MARKER", raising=False)
    try:
        llm_config.load_env()
        assert os.environ.get("MAPLE_TEST_ENV_MARKER") == "from_consumer"
    finally:
        os.environ.pop("MAPLE_TEST_ENV_MARKER", None)


def test_rag_load_env_prefers_repository_root_when_pyproject_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _write_text(repo_root / "pyproject.toml", "[project]\n")
    _write_text(repo_root / ".env", "MAPLE_TEST_RAG_ENV_MARKER=from_repo\n")
    consumer_dir = tmp_path / "consumer"
    consumer_dir.mkdir()
    _write_text(
        consumer_dir / ".env",
        "MAPLE_TEST_RAG_ENV_MARKER=from_cwd\nMAPLE_TEST_RAG_ENV_CWD_ONLY=1\n",
    )
    monkeypatch.chdir(consumer_dir)
    monkeypatch.setattr(rag_config, "PROJECT_ROOT", repo_root)
    monkeypatch.setattr(rag_config, "load_env", _REAL_RAG_LOAD_ENV)
    monkeypatch.delenv("MAPLE_TEST_RAG_ENV_MARKER", raising=False)
    monkeypatch.delenv("MAPLE_TEST_RAG_ENV_CWD_ONLY", raising=False)
    try:
        rag_config.load_env()
        assert os.environ.get("MAPLE_TEST_RAG_ENV_MARKER") == "from_repo"
        assert "MAPLE_TEST_RAG_ENV_CWD_ONLY" not in os.environ
    finally:
        os.environ.pop("MAPLE_TEST_RAG_ENV_MARKER", None)
        os.environ.pop("MAPLE_TEST_RAG_ENV_CWD_ONLY", None)


def test_rag_load_env_walks_up_from_cwd_for_wheel_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_parent = tmp_path / "lib"
    install_parent.mkdir()
    consumer_dir = tmp_path / "consumer"
    nested_dir = consumer_dir / "nested"
    nested_dir.mkdir(parents=True)
    _write_text(consumer_dir / ".env", "MAPLE_TEST_RAG_ENV_MARKER=from_consumer\n")
    monkeypatch.chdir(nested_dir)
    monkeypatch.setattr(rag_config, "PROJECT_ROOT", install_parent)
    monkeypatch.setattr(rag_config, "load_env", _REAL_RAG_LOAD_ENV)
    monkeypatch.delenv("MAPLE_TEST_RAG_ENV_MARKER", raising=False)
    try:
        rag_config.load_env()
        assert os.environ.get("MAPLE_TEST_RAG_ENV_MARKER") == "from_consumer"
    finally:
        os.environ.pop("MAPLE_TEST_RAG_ENV_MARKER", None)


def test_packages_ship_py_typed_markers() -> None:
    for package in (maple, maple.llm, maple.rag):
        assert package.__file__ is not None
        marker = Path(package.__file__).with_name("py.typed")
        assert marker.is_file()


def test_package_facades_are_curated() -> None:
    assert maple.__all__ == []
    assert 0 < len(maple.llm.__all__) <= 20
    assert 0 < len(maple.rag.__all__) <= 20
    for package in (maple.llm, maple.rag):
        for name in package.__all__:
            assert hasattr(package, name), name
    assert "LLMErrorCategory" not in maple.llm.__all__
    assert not hasattr(maple.llm, "LLMErrorCategory")
    assert "RagError" not in maple.rag.__all__
    assert not hasattr(maple.rag, "RagError")

def test_framework_ships_no_business_demo_modules() -> None:
    import importlib.util

    for module_name in (
        "maple.main",
        "maple.llm.tools.weather",
        "maple.llm.tools.order",
        "maple.llm.tools.after_sales",
    ):
        assert importlib.util.find_spec(module_name) is None, module_name

def test_distribution_name_uses_maple_agent_with_maple_namespace() -> None:
    import tomllib

    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert data["project"]["name"] == "maple-agent"
    assert data["tool"]["uv"]["build-backend"]["module-name"] == ["maple"]
    assert "scripts" not in data["project"]
