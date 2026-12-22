from __future__ import annotations

import math

import pytest
from pydantic import SecretStr, ValidationError

from maple.llm.config import (
    ENV_LLM_API_KEY,
    ENV_LLM_BASE_URL,
    ENV_LLM_HISTORY_MAX_MESSAGES,
    ENV_LLM_MAX_ITERATIONS,
    ENV_LLM_MODEL,
    ENV_LLM_PROVIDER,
    ENV_LLM_TIMEOUT_SECONDS,
    ENV_LLM_TOOL_TIMEOUT_SECONDS,
    LLMSettings,
    get_api_key,
    get_base_url,
    get_model,
    load_settings,
    require_env,
)
from maple.llm.errors import LLMConfigurationError


def _set_required_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_LLM_MODEL, "gpt-test")
    monkeypatch.setenv(ENV_LLM_BASE_URL, "https://example.invalid/v1")
    monkeypatch.setenv(ENV_LLM_API_KEY, "sk-super-secret")


def test_load_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required_env(monkeypatch)
    settings = load_settings()
    assert settings.provider == "openai"
    assert settings.model == "gpt-test"
    assert settings.base_url == "https://example.invalid/v1"
    assert settings.api_key.get_secret_value() == "sk-super-secret"
    assert settings.timeout_seconds == 30.0
    assert settings.default_max_iterations == 25
    assert settings.history_max_messages == 50
    assert settings.tool_timeout_seconds == 10.0


def test_load_settings_normalizes_and_parses_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required_env(monkeypatch)
    monkeypatch.setenv(ENV_LLM_PROVIDER, "  OpenAi ")
    monkeypatch.setenv(ENV_LLM_MODEL, "  model-x ")
    monkeypatch.setenv(ENV_LLM_BASE_URL, "  https://example.invalid/v1 ")
    monkeypatch.setenv(ENV_LLM_TIMEOUT_SECONDS, " 12.5 ")
    monkeypatch.setenv(ENV_LLM_MAX_ITERATIONS, " 7 ")
    monkeypatch.setenv(ENV_LLM_HISTORY_MAX_MESSAGES, " 9 ")
    monkeypatch.setenv(ENV_LLM_TOOL_TIMEOUT_SECONDS, " 2.5 ")
    settings = load_settings()
    assert settings.provider == "openai"
    assert settings.model == "model-x"
    assert settings.base_url == "https://example.invalid/v1"
    assert settings.timeout_seconds == 12.5
    assert settings.default_max_iterations == 7
    assert settings.history_max_messages == 9
    assert settings.tool_timeout_seconds == 2.5


@pytest.mark.parametrize(
    "missing",
    [
        ENV_LLM_MODEL,
        ENV_LLM_BASE_URL,
        ENV_LLM_API_KEY,
    ],
)
def test_missing_required_env_names_variable(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    _set_required_env(monkeypatch)
    monkeypatch.delenv(missing, raising=False)
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_settings()
    assert missing in str(excinfo.value)
    assert "sk-super-secret" not in str(excinfo.value)


@pytest.mark.parametrize("missing", [ENV_LLM_MODEL, ENV_LLM_BASE_URL, ENV_LLM_API_KEY])
def test_blank_required_env_names_variable(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    _set_required_env(monkeypatch)
    monkeypatch.setenv(missing, "   ")
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_settings()
    assert missing in str(excinfo.value)


def test_blank_provider_fails_with_variable_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required_env(monkeypatch)
    monkeypatch.setenv(ENV_LLM_PROVIDER, "   ")
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_settings()
    assert ENV_LLM_PROVIDER in str(excinfo.value)


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        (ENV_LLM_TIMEOUT_SECONDS, "abc"),
        (ENV_LLM_TIMEOUT_SECONDS, "0"),
        (ENV_LLM_TIMEOUT_SECONDS, "-1"),
        (ENV_LLM_TIMEOUT_SECONDS, "nan"),
        (ENV_LLM_TIMEOUT_SECONDS, "inf"),
        (ENV_LLM_TOOL_TIMEOUT_SECONDS, "abc"),
        (ENV_LLM_TOOL_TIMEOUT_SECONDS, "0"),
        (ENV_LLM_MAX_ITERATIONS, "abc"),
        (ENV_LLM_MAX_ITERATIONS, "0"),
        (ENV_LLM_MAX_ITERATIONS, "1.5"),
        (ENV_LLM_HISTORY_MAX_MESSAGES, "abc"),
        (ENV_LLM_HISTORY_MAX_MESSAGES, "-2"),
    ],
)
def test_invalid_optional_numeric_env_names_variable(
    monkeypatch: pytest.MonkeyPatch, name: str, raw: str
) -> None:
    _set_required_env(monkeypatch)
    monkeypatch.setenv(name, raw)
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_settings()
    assert name in str(excinfo.value)


def test_blank_optional_numeric_env_uses_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required_env(monkeypatch)
    monkeypatch.setenv(ENV_LLM_TIMEOUT_SECONDS, "  ")
    monkeypatch.setenv(ENV_LLM_MAX_ITERATIONS, "")
    monkeypatch.setenv(ENV_LLM_HISTORY_MAX_MESSAGES, " ")
    monkeypatch.setenv(ENV_LLM_TOOL_TIMEOUT_SECONDS, "")
    settings = load_settings()
    assert settings.timeout_seconds == 30.0
    assert settings.default_max_iterations == 25
    assert settings.history_max_messages == 50
    assert settings.tool_timeout_seconds == 10.0


def test_unknown_provider_is_kept_for_registry_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_required_env(monkeypatch)
    monkeypatch.setenv(ENV_LLM_PROVIDER, "Anthropic")
    assert load_settings().provider == "anthropic"


def test_secret_hygiene_in_settings_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required_env(monkeypatch)
    settings = load_settings()
    assert "sk-super-secret" not in repr(settings)
    assert "sk-super-secret" not in str(settings.api_key)
    monkeypatch.setenv(ENV_LLM_TIMEOUT_SECONDS, "0")
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_settings()
    assert "sk-super-secret" not in str(excinfo.value)
    assert ENV_LLM_TIMEOUT_SECONDS in str(excinfo.value)


def test_getters_and_require_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required_env(monkeypatch)
    assert get_model() == "gpt-test"
    assert get_base_url() == "https://example.invalid/v1"
    assert get_api_key() == "sk-super-secret"
    monkeypatch.setenv("LLM_TEST_VAR", " value ")
    assert require_env("LLM_TEST_VAR") == "value"
    monkeypatch.delenv("LLM_TEST_VAR", raising=False)
    with pytest.raises(LLMConfigurationError) as excinfo:
        require_env("LLM_TEST_VAR")
    assert "LLM_TEST_VAR" in str(excinfo.value)


def test_llm_settings_direct_validation() -> None:
    settings = LLMSettings(
        model="m",
        base_url="https://example.invalid",
        api_key=SecretStr("secret"),
    )
    assert settings.provider == "openai"
    with pytest.raises(ValidationError):
        LLMSettings(model=" ", base_url="u", api_key=SecretStr("s"))
    with pytest.raises(ValidationError):
        LLMSettings(model="m", base_url="u", api_key=SecretStr(" "))
    with pytest.raises(ValidationError):
        LLMSettings(model="m", base_url="u", api_key=SecretStr("s"), timeout_seconds=math.nan)
    with pytest.raises(ValidationError):
        LLMSettings(model="m", base_url="u", api_key=SecretStr("s"), history_max_messages=0)
