from __future__ import annotations

import uuid
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from .backend import RagBackend
from .contracts import (
    BackendCapabilities,
    DocumentRecord,
    FilterCondition,
    FilterOperator,
    FilterValue,
    MetadataFilter,
    RetrievalMode,
    RetrievalRequest,
)
from .errors import (
    RagCollectionNotFoundError,
    RagDimensionMismatchError,
    RagError,
)

_DIMENSION = 4
_VECTOR = [1.0, 0.0, 0.0, 0.0]
_DOC_VECTOR = [1.0, 0.0, 0.0, 0.0]


class ConformanceCheckResult(BaseModel):
    """单项契约一致性检查结果。"""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, description="检查项名称")
    passed: bool = Field(description="是否通过")
    message: str = Field(min_length=1, description="通过说明或失败原因")


class ConformanceReport(BaseModel):
    """契约一致性检查报告。"""

    model_config = ConfigDict(frozen=True)

    results: list[ConformanceCheckResult] = Field(
        default_factory=list, description="按执行顺序排列的检查结果"
    )

    @property
    def passed(self) -> bool:
        """是否全部检查通过。"""
        return bool(self.results) and all(result.passed for result in self.results)

    @property
    def failed_names(self) -> list[str]:
        """未通过的检查项名称。"""
        return [result.name for result in self.results if not result.passed]


class RagConformanceRunner:
    """框架无关的 RAG 后端契约一致性检查运行器。"""

    def _assert(self, condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)


    def _assert_raises(self,
        expected: type[RagError],
        action: Callable[[], object],
        label: str,
    ) -> None:
        try:
            _ = action()
        except expected:
            return
        except Exception as exc:
            raise AssertionError(
                f"{label}: 期望 {expected.__name__}，实际 {type(exc).__name__}"
            ) from exc
        raise AssertionError(f"{label}: 期望 {expected.__name__}，但未抛出异常")


    def _unique_name(self, prefix: str) -> str:
        return f"rag_conformance_{prefix}_{uuid.uuid4().hex[:10]}"


    def _cleanup(self, backend: RagBackend, name: str) -> None:
        try:
            backend.delete_collection(name)
        except Exception:
            return


    def _choose_mode(self, capabilities: BackendCapabilities) -> RetrievalMode:
        if RetrievalMode.VECTOR in capabilities.supported_modes:
            return RetrievalMode.VECTOR
        if RetrievalMode.KEYWORD in capabilities.supported_modes:
            return RetrievalMode.KEYWORD
        if RetrievalMode.HYBRID in capabilities.supported_modes:
            return RetrievalMode.HYBRID
        raise AssertionError("后端未声明任何检索模式")


    def _make_request(self,
        collection: str,
        mode: RetrievalMode,
        *,
        query: str = "needle",
        query_vector: list[float] | None = None,
        top_k: int = 5,
        min_score: float | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> RetrievalRequest:
        vector = list(query_vector if query_vector is not None else _VECTOR)
        if mode is RetrievalMode.VECTOR:
            return RetrievalRequest(
                collection=collection,
                mode=mode,
                query_vector=vector,
                top_k=top_k,
                min_score=min_score,
                filter=metadata_filter,
            )
        if mode is RetrievalMode.KEYWORD:
            return RetrievalRequest(
                collection=collection,
                mode=mode,
                query=query,
                top_k=top_k,
                min_score=min_score,
                filter=metadata_filter,
            )
        return RetrievalRequest(
            collection=collection,
            mode=mode,
            query=query,
            query_vector=vector,
            top_k=top_k,
            min_score=min_score,
            filter=metadata_filter,
        )


    def _document(self,
        doc_id: str,
        content: str,
        metadata: dict[str, str | int | float | bool] | None = None,
        vector: list[float] | None = None,
    ) -> DocumentRecord:
        return DocumentRecord(
            id=doc_id,
            content=content,
            metadata=metadata or {},
            vector=list(vector if vector is not None else _DOC_VECTOR),
        )


    def _check_capabilities_valid(self,
        backend: RagBackend, backend_id: str | None
    ) -> None:
        capabilities = backend.capabilities
        self._assert(bool(capabilities.backend_id), "backend_id 不能为空")
        if backend_id is not None:
            self._assert(
                capabilities.backend_id == backend_id.strip().lower(),
                f"backend_id 不一致: {capabilities.backend_id} != {backend_id}",
            )
        self._assert(bool(capabilities.supported_modes), "supported_modes 不能为空")
        self._assert(
            FilterOperator.EQ in capabilities.supported_filter_operators,
            "supported_filter_operators 必须包含 eq",
        )
        self._assert(
            capabilities.max_batch_size is None or capabilities.max_batch_size >= 1,
            "max_batch_size 必须为正整数或 None",
        )


    def _check_collection_lifecycle(self,
        backend: RagBackend, backend_id: str | None
    ) -> None:
        name = self._unique_name("lifecycle")
        try:
            created = backend.ensure_collection(name, dimension=_DIMENSION)
            self._assert(created.name == name, "ensure_collection 返回名称不一致")
            self._assert(
                created.dimension == _DIMENSION,
                f"ensure_collection 未使用指定维度: {created.dimension}",
            )
            again = backend.ensure_collection(name, dimension=_DIMENSION)
            self._assert(
                again.name == name and again.dimension == _DIMENSION,
                "ensure_collection 必须幂等",
            )
            self._assert_raises(
                RagDimensionMismatchError,
                lambda: backend.ensure_collection(name, dimension=_DIMENSION + 1),
                "集合维度冲突",
            )
            fetched = backend.get_collection(name)
            self._assert(
                fetched.name == name and fetched.dimension == _DIMENSION,
                "get_collection 返回与创建结果不一致",
            )
            listed = backend.list_collections()
            names = [info.name for info in listed]
            self._assert(name in names, "list_collections 未包含已创建集合")
            self._assert(names == sorted(names), "list_collections 必须按名称升序")
            backend.delete_collection(name)
            self._assert_raises(
                RagCollectionNotFoundError,
                lambda: backend.get_collection(name),
                "删除后获取集合",
            )
            backend.delete_collection(name)
        finally:
            self._cleanup(backend, name)


    def _check_missing_collection_error(self,
        backend: RagBackend, backend_id: str | None
    ) -> None:
        name = self._unique_name("missing")
        capabilities = backend.capabilities
        mode = self._choose_mode(capabilities)
        try:
            self._assert_raises(
                RagCollectionNotFoundError,
                lambda: backend.get_collection(name),
                "获取不存在的集合",
            )
            self._assert_raises(
                RagCollectionNotFoundError,
                lambda: backend.upsert(name, [self._document("1", "needle")]),
                "向不存在的集合写入",
            )
            self._assert_raises(
                RagCollectionNotFoundError,
                lambda: backend.delete(name, ids=["1"]),
                "从不存在的集合删除",
            )
            request = self._make_request(name, mode)
            self._assert_raises(
                RagCollectionNotFoundError,
                lambda: backend.retrieve(request),
                "从不存在的集合检索",
            )
        finally:
            self._cleanup(backend, name)


    def _check_empty_retrieval(self, backend: RagBackend, backend_id: str | None) -> None:
        name = self._unique_name("empty")
        try:
            backend.ensure_collection(name, dimension=_DIMENSION)
            mode = self._choose_mode(backend.capabilities)
            items = backend.retrieve(self._make_request(name, mode, top_k=3))
            self._assert(items == [], "空集合检索应返回空列表")
        finally:
            self._cleanup(backend, name)


    def _check_upsert_idempotent(self, backend: RagBackend, backend_id: str | None) -> None:
        name = self._unique_name("upsert")
        try:
            backend.ensure_collection(name, dimension=_DIMENSION)
            report = backend.upsert(
                name,
                [
                    self._document("a", "alpha original", {"tag": "x"}),
                    self._document("b", "beta", {"tag": "y"}),
                ],
            )
            self._assert(report.succeeded == ["a", "b"], "批量写入成功项不符合预期")
            self._assert(not report.failed, "正常写入不应包含失败项")
            self._assert(not report.has_failures, "has_failures 应为 False")
            self._assert(not report.partial_failure, "partial_failure 应为 False")

            updated = backend.upsert(
                name,
                [self._document("a", "alpha updated", {"tag": "x2"})],
            )
            self._assert(updated.succeeded == ["a"], "同 ID 覆盖写入应成功")
            info = backend.get_collection(name)
            if info.document_count is not None:
                self._assert(info.document_count == 2, "同 ID 写入不应增加记录数")

            mode = self._choose_mode(backend.capabilities)
            items = backend.retrieve(
                self._make_request(name, mode, query="alpha", top_k=5)
            )
            matching_a = [item for item in items if item.id == "a"]
            self._assert(len(matching_a) == 1, "同 ID 写入后结果不得重复")
            self._assert(
                matching_a[0].content == "alpha updated",
                "同 ID 写入应覆盖内容",
            )
        finally:
            self._cleanup(backend, name)


    def _check_retrieval_modes_and_scores(self,
        backend: RagBackend, backend_id: str | None
    ) -> None:
        name = self._unique_name("modes")
        try:
            backend.ensure_collection(name, dimension=_DIMENSION)
            backend.upsert(
                name,
                [
                    self._document("a", "apple banana", {"tag": "fruit"}),
                    self._document("b", "carrot", {"tag": "veg"}, [0.0, 1.0, 0.0, 0.0]),
                ],
            )
            capabilities = backend.capabilities
            for mode in sorted(capabilities.supported_modes, key=lambda item: item.value):
                request = self._make_request(name, mode, query="apple", top_k=5)
                items = backend.retrieve(request)
                self._assert(bool(items), f"模式 {mode.value} 对匹配文档应返回结果")
                self._assert(len(items) <= 5, "结果数量超过 top_k")
                self._assert(
                    len({item.id for item in items}) == len(items),
                    f"模式 {mode.value} 返回重复 ID",
                )
                for item in items:
                    self._assert(
                        0.0 <= item.score <= 1.0,
                        f"模式 {mode.value} 分数越界: {item.score}",
                    )
                limited = backend.retrieve(
                    self._make_request(name, mode, query="apple", top_k=1)
                )
                self._assert(len(limited) <= 1, f"模式 {mode.value} 未遵守 top_k 限制")
        finally:
            self._cleanup(backend, name)


    def _check_metadata_filter_eq(self,
        backend: RagBackend, backend_id: str | None
    ) -> None:
        name = self._unique_name("filter_eq")
        try:
            backend.ensure_collection(name, dimension=_DIMENSION)
            backend.upsert(
                name,
                [
                    self._document("fruit", "needle fruit", {"tag": "fruit"}),
                    self._document("veg", "needle veg", {"tag": "veg"}),
                ],
            )
            mode = self._choose_mode(backend.capabilities)
            fruit_filter = MetadataFilter(
                conditions=[
                    FilterCondition(
                        field="tag", operator=FilterOperator.EQ, value="fruit"
                    )
                ]
            )
            items = backend.retrieve(
                self._make_request(
                    name, mode, query="needle", metadata_filter=fruit_filter
                )
            )
            self._assert(
                {item.id for item in items} == {"fruit"},
                "eq 过滤未按预期筛选文档",
            )
            self._assert(
                all(item.metadata.get("tag") == "fruit" for item in items),
                "eq 过滤结果元数据不符合预期",
            )
            no_match = MetadataFilter(
                conditions=[
                    FilterCondition(
                        field="tag", operator=FilterOperator.EQ, value="missing"
                    )
                ]
            )
            self._assert(
                backend.retrieve(
                    self._make_request(
                        name, mode, query="needle", metadata_filter=no_match
                    )
                )
                == [],
                "过滤无匹配时应返回空列表",
            )
        finally:
            self._cleanup(backend, name)


    def _check_declared_filter_operators(self,
        backend: RagBackend, backend_id: str | None
    ) -> None:
        name = self._unique_name("filter_ops")
        try:
            backend.ensure_collection(name, dimension=_DIMENSION)
            backend.upsert(
                name,
                [
                    self._document("one", "needle one", {"num": 1}),
                    self._document("two", "needle two", {"num": 5}),
                ],
            )
            capabilities = backend.capabilities
            mode = self._choose_mode(capabilities)
            expectations: dict[FilterOperator, tuple[FilterValue, set[str]]] = {
                FilterOperator.EQ: (1, {"one"}),
                FilterOperator.IN: ([1], {"one"}),
                FilterOperator.GTE: (3, {"two"}),
                FilterOperator.LTE: (3, {"one"}),
            }
            for operator in sorted(
                capabilities.supported_filter_operators, key=lambda item: item.value
            ):
                value, expected_ids = expectations[operator]
                metadata_filter = MetadataFilter(
                    conditions=[
                        FilterCondition(
                            field="num", operator=operator, value=value
                        )
                    ]
                )
                items = backend.retrieve(
                    self._make_request(
                        name, mode, query="needle", metadata_filter=metadata_filter
                    )
                )
                actual_ids = {item.id for item in items}
                self._assert(
                    actual_ids == expected_ids,
                    f"过滤操作符 {operator.value} 结果不符: {actual_ids}",
                )
        finally:
            self._cleanup(backend, name)


    def _check_delete_by_ids_idempotent(self,
        backend: RagBackend, backend_id: str | None
    ) -> None:
        name = self._unique_name("delete_ids")
        try:
            backend.ensure_collection(name, dimension=_DIMENSION)
            backend.upsert(
                name,
                [
                    self._document("a", "needle alpha"),
                    self._document("b", "needle beta"),
                ],
            )
            first = backend.delete(name, ids=["a", "missing"])
            self._assert(first.collection == name, "删除结果集合名不一致")
            self._assert(
                set(first.requested_ids) == {"a", "missing"},
                "requested_ids 不符合预期",
            )
            self._assert(set(first.deleted_ids) == {"a"}, "deleted_ids 不符合预期")
            self._assert(first.deleted_count == 1, "deleted_count 应为 1")
            second = backend.delete(name, ids=["a", "missing"])
            self._assert(second.deleted_count == 0, "重复删除不存在 ID 应幂等")
            self._assert(second.deleted_ids == [], "重复删除不应返回 deleted_ids")
            mode = self._choose_mode(backend.capabilities)
            items = backend.retrieve(
                self._make_request(name, mode, query="needle", top_k=5)
            )
            ids = {item.id for item in items}
            self._assert("a" not in ids, "已删除文档仍出现在检索结果中")
            self._assert("b" in ids, "未删除文档应仍可检索")
        finally:
            self._cleanup(backend, name)


    def _check_filter_delete_if_supported(self,
        backend: RagBackend, backend_id: str | None
    ) -> str | None:
        capabilities = backend.capabilities
        if not capabilities.supports_filter_delete:
            return "后端未声明支持过滤删除，跳过"
        name = self._unique_name("filter_delete")
        try:
            backend.ensure_collection(name, dimension=_DIMENSION)
            backend.upsert(
                name,
                [
                    self._document("fruit", "needle fruit", {"tag": "fruit"}),
                    self._document("veg", "needle veg", {"tag": "veg"}),
                ],
            )
            metadata_filter = MetadataFilter(
                conditions=[
                    FilterCondition(
                        field="tag", operator=FilterOperator.EQ, value="fruit"
                    )
                ]
            )
            result = backend.delete(name, filter=metadata_filter)
            self._assert(result.deleted_count == 1, "过滤删除数量不符")
            self._assert(set(result.deleted_ids) == {"fruit"}, "过滤删除 ID 不符")
            mode = self._choose_mode(capabilities)
            items = backend.retrieve(
                self._make_request(name, mode, query="needle", top_k=5)
            )
            ids = {item.id for item in items}
            self._assert("fruit" not in ids, "过滤删除的文档仍可检索")
            self._assert("veg" in ids, "未被过滤删除的文档应仍可检索")
        finally:
            self._cleanup(backend, name)
        return None


    def _check_scores_and_order_invariants(self,
        backend: RagBackend, backend_id: str | None
    ) -> None:
        name = self._unique_name("order")
        try:
            backend.ensure_collection(name, dimension=_DIMENSION)
            backend.upsert(
                name,
                [
                    self._document("c", "needle c", {"rank": 3}),
                    self._document("a", "needle a", {"rank": 1}),
                    self._document("b", "needle b", {"rank": 2}),
                ],
            )
            capabilities = backend.capabilities
            for mode in sorted(capabilities.supported_modes, key=lambda item: item.value):
                items = backend.retrieve(
                    self._make_request(name, mode, query="needle", top_k=10)
                )
                self._assert(bool(items), f"模式 {mode.value} 应返回结果")
                for item in items:
                    self._assert(
                        0.0 <= item.score <= 1.0,
                        f"模式 {mode.value} 分数越界: {item.score}",
                    )
                order_keys = [(-item.score, item.id) for item in items]
                self._assert(
                    order_keys == sorted(order_keys),
                    f"模式 {mode.value} 排序必须为分数降序、同分按 ID 升序",
                )
                self._assert(
                    len({item.id for item in items}) == len(items),
                    f"模式 {mode.value} 结果 ID 不得重复",
                )
        finally:
            self._cleanup(backend, name)




    @property
    def _check_definitions(
        self,
    ) -> tuple[
        tuple[str, Callable[[RagBackend, str | None], str | None]], ...
    ]:
        return (
            ("capabilities_valid", self._check_capabilities_valid),
            ("collection_lifecycle", self._check_collection_lifecycle),
            ("missing_collection_error", self._check_missing_collection_error),
            ("empty_retrieval", self._check_empty_retrieval),
            ("upsert_idempotent", self._check_upsert_idempotent),
            ("retrieval_modes_and_scores", self._check_retrieval_modes_and_scores),
            ("metadata_filter_eq", self._check_metadata_filter_eq),
            ("declared_filter_operators", self._check_declared_filter_operators),
            ("delete_by_ids_idempotent", self._check_delete_by_ids_idempotent),
            ("filter_delete_if_supported", self._check_filter_delete_if_supported),
            ("scores_and_order_invariants", self._check_scores_and_order_invariants),
        )

    def run(self,
        backend_factory: Callable[[], RagBackend],
        *,
        backend_id: str | None = None,
    ) -> ConformanceReport:
        """运行框架无关的契约一致性检查并返回结构化报告。"""
        try:
            backend = backend_factory()
        except Exception as exc:
            return ConformanceReport(
                results=[
                    ConformanceCheckResult(
                        name="backend_factory",
                        passed=False,
                        message=f"创建后端失败: {type(exc).__name__}",
                    )
                ]
            )

        results: list[ConformanceCheckResult] = []
        for name, check in self._check_definitions:
            try:
                message = check(backend, backend_id)
                results.append(
                    ConformanceCheckResult(
                        name=name,
                        passed=True,
                        message=message or "通过",
                    )
                )
            except RagError as exc:
                results.append(
                    ConformanceCheckResult(
                        name=name,
                        passed=False,
                        message=f"{exc.category.value}: {exc.message}",
                    )
                )
            except AssertionError as exc:
                results.append(
                    ConformanceCheckResult(
                        name=name,
                        passed=False,
                        message=str(exc) or "断言失败",
                    )
                )
            except Exception as exc:
                results.append(
                    ConformanceCheckResult(
                        name=name,
                        passed=False,
                        message=f"未预期异常: {type(exc).__name__}",
                    )
                )

        return ConformanceReport(results=results)

_DEFAULT_RUNNER = RagConformanceRunner()


def run_conformance(
    backend_factory: Callable[[], RagBackend],
    *,
    backend_id: str | None = None,
) -> ConformanceReport:
    """兼容入口：委托 `RagConformanceRunner.run`。"""
    return _DEFAULT_RUNNER.run(backend_factory, backend_id=backend_id)


__all__ = [
    "ConformanceCheckResult",
    "ConformanceReport",
    "RagConformanceRunner",
    "run_conformance",
]
