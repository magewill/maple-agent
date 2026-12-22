from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from .config import LLMSettings
from .contracts import (
    ProviderCapabilities,
    ProviderConformanceCheckResult,
    ProviderConformanceReport,
)
from .errors import LLMError
from .factory import create_builtin_provider_registry
from .registry import ProviderRegistry

_TIMEOUT_PROBE_MESSAGE = "conformance timeout probe"


class ProviderConformanceRunner:
    """提供方契约离线一致性检查运行器。"""

    def _check(
        self,
        results: list[ProviderConformanceCheckResult],
        name: str,
        passed: bool,
        message: str,
    ) -> None:
        results.append(
            ProviderConformanceCheckResult(
                name=name,
                passed=passed,
                message=message or ("通过" if passed else "失败"),
            )
        )

    def _check_declaration(
        self, provider_id: str, capabilities: ProviderCapabilities
    ) -> tuple[bool, str]:
        if capabilities.provider_id != provider_id:
            return (
                False,
                f"能力声明 provider_id 不一致: {capabilities.provider_id}",
            )
        if not capabilities.supported:
            if capabilities.reason is None or not capabilities.reason.strip():
                return False, "不受支持的提供方缺少 reason"
            if (
                capabilities.supports_tool_calling
                or capabilities.supports_structured_output
                or capabilities.supports_streaming
                or capabilities.supports_timeout
            ):
                return False, "不受支持的提供方不能声明任何能力为 True"
            return True, "不受支持提供方声明一致"
        return True, "提供方能力声明一致"

    def _probe_settings(self, provider_id: str) -> LLMSettings:
        return LLMSettings(
            provider=provider_id,
            model="conformance-model",
            base_url="https://example.invalid/v1",
            api_key=SecretStr("conformance-secret"),
        )

    def run(
        self,
        provider_id: str,
        *,
        registry: ProviderRegistry | None = None,
    ) -> ProviderConformanceReport:
        """对提供方适配器运行可复用的离线一致性检查并返回报告。

        检查项：适配器注册与懒加载、能力声明一致性、支持项模型创建（离线构造，不发起网络请求）
        与异常分类。单项失败不中断后续独立检查。
        """
        active_registry = registry or create_builtin_provider_registry()
        normalized = active_registry.normalize_id(provider_id)
        results: list[ProviderConformanceCheckResult] = []

        try:
            adapter = active_registry.get_adapter(normalized)
        except LLMError as exc:
            self._check(
                results, "provider_registration", False, str(exc)
            )
            return ProviderConformanceReport(
                provider_id=normalized, results=results
            )
        except Exception as exc:  # noqa: BLE001 一致性检查不泄露底层异常细节
            self._check(
                results,
                "provider_registration",
                False,
                f"提供方加载失败: {type(exc).__name__}",
            )
            return ProviderConformanceReport(
                provider_id=normalized, results=results
            )
        capabilities = adapter.capabilities
        self._check(
            results, "provider_registration", True, "提供方适配器已注册并可加载"
        )

        passed, message = self._check_declaration(normalized, capabilities)
        self._check(results, "capabilities_declaration", passed, message)

        if not capabilities.supported:
            self._check(
                results,
                "model_creation",
                True,
                "提供方不受支持（已知声明），跳过模型创建检查",
            )
        else:
            try:
                model = active_registry.create_model(
                    self._probe_settings(normalized)
                )
                if isinstance(model, BaseChatModel):
                    self._check(
                        results, "model_creation", True, "离线模型构造成功"
                    )
                else:
                    self._check(
                        results, "model_creation", False, "构造结果不是模型实例"
                    )
            except LLMError as exc:
                self._check(results, "model_creation", False, str(exc))
            except Exception as exc:  # noqa: BLE001 一致性检查不泄露底层敏感文本
                self._check(
                    results,
                    "model_creation",
                    False,
                    f"模型构造失败: {type(exc).__name__}",
                )

        try:
            classified = adapter.classify_error(
                TimeoutError(_TIMEOUT_PROBE_MESSAGE)
            )
            if isinstance(classified, LLMError):
                self._check(
                    results,
                    "error_classification",
                    True,
                    f"超时探针分类为 {type(classified).__name__}",
                )
            else:
                self._check(
                    results,
                    "error_classification",
                    False,
                    "异常分类结果不是 LLMError",
                )
        except Exception as exc:  # noqa: BLE001 一致性检查隔离单项失败
            self._check(
                results,
                "error_classification",
                False,
                f"异常分类失败: {type(exc).__name__}",
            )

        return ProviderConformanceReport(provider_id=normalized, results=results)


_DEFAULT_RUNNER = ProviderConformanceRunner()


def run_provider_conformance(
    provider_id: str,
    *,
    registry: ProviderRegistry | None = None,
) -> ProviderConformanceReport:
    """兼容入口：委托 `ProviderConformanceRunner.run`。"""
    return _DEFAULT_RUNNER.run(provider_id, registry=registry)
