from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import ErrorCategory

MetadataScalar = str | int | float | bool
MetadataMap = dict[str, MetadataScalar]
FilterValue = MetadataScalar | list[MetadataScalar]


class RetrievalMode(StrEnum):
    """检索模式。"""

    VECTOR = "vector"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


class FilterOperator(StrEnum):
    """元数据过滤操作符。"""

    EQ = "eq"
    IN = "in"
    GTE = "gte"
    LTE = "lte"


def _require_non_blank(value: str, label: str = "值") -> str:
    if not value.strip():
        raise ValueError(f"{label}不能为空白")
    return value


def _validate_vector_values(value: list[float], label: str) -> list[float]:
    if not value:
        raise ValueError(f"{label}不能为空向量")
    if any(not math.isfinite(item) for item in value):
        raise ValueError(f"{label}不能包含非有限值")
    return value


class BackendCapabilities(BaseModel):
    """后端身份与能力声明。"""

    model_config = ConfigDict(frozen=True)

    backend_id: str = Field(min_length=1, description="后端唯一标识（小写）")
    supported_modes: frozenset[RetrievalMode] = Field(
        description="支持的检索模式集合"
    )
    supported_filter_operators: frozenset[FilterOperator] = Field(
        description="支持的元数据过滤操作符集合，必须包含 eq"
    )
    supports_server_embedding: bool = Field(
        default=False, description="是否支持服务端嵌入生成"
    )
    supports_filter_delete: bool = Field(
        default=False, description="是否支持按过滤条件删除"
    )
    max_batch_size: int | None = Field(
        default=None, ge=1, description="单次批量写入上限，None 表示不声明上限"
    )

    @field_validator("backend_id")
    @classmethod
    def _normalize_backend_id(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("backend_id 不能为空白")
        return normalized

    @model_validator(mode="after")
    def _validate_capabilities(self) -> Self:
        if not self.supported_modes:
            raise ValueError("supported_modes 不能为空")
        if not self.supported_filter_operators:
            raise ValueError("supported_filter_operators 不能为空")
        if FilterOperator.EQ not in self.supported_filter_operators:
            raise ValueError("supported_filter_operators 必须包含 eq")
        return self


class CollectionInfo(BaseModel):
    """集合信息。"""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, description="集合名称")
    dimension: int | None = Field(
        default=None, ge=1, description="集合向量维度，None 表示尚未确定"
    )
    document_count: int | None = Field(
        default=None, ge=0, description="集合内分块数量，None 表示未知"
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _require_non_blank(value, "集合名称")


class DocumentRecord(BaseModel):
    """文档分块记录。"""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    id: str = Field(min_length=1, description="调用方提供的稳定 ID")
    content: str = Field(min_length=1, description="分块文本内容")
    metadata: MetadataMap = Field(
        default_factory=dict, description="来源与结构化元数据"
    )
    vector: list[float] | None = Field(
        default=None, description="可选预计算向量"
    )

    @field_validator("id", "content")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return _require_non_blank(value)

    @field_validator("vector")
    @classmethod
    def _validate_vector(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        return _validate_vector_values(value, "向量")


class FilterCondition(BaseModel):
    """单条元数据过滤条件。"""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    field: str = Field(min_length=1, description="元数据字段名")
    operator: FilterOperator = Field(
        default=FilterOperator.EQ, description="过滤操作符"
    )
    value: FilterValue = Field(description="过滤比较值")

    @field_validator("field")
    @classmethod
    def _validate_field(cls, value: str) -> str:
        return _require_non_blank(value, "过滤字段")

    @model_validator(mode="after")
    def _validate_value_shape(self) -> Self:
        if self.operator is FilterOperator.IN:
            if not isinstance(self.value, list) or not self.value:
                raise ValueError("in 操作符要求 value 为非空标量列表")
        elif isinstance(self.value, list):
            raise ValueError(f"{self.operator.value} 操作符要求 value 为单个标量")
        return self


class MetadataFilter(BaseModel):
    """元数据过滤条件集合，条件之间为逻辑 AND。"""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    conditions: list[FilterCondition] = Field(
        min_length=1, description="至少一条过滤条件"
    )

    @property
    def operators(self) -> frozenset[FilterOperator]:
        """返回过滤条件涉及的操作符集合。"""
        return frozenset(condition.operator for condition in self.conditions)


class RetrievalRequest(BaseModel):
    """检索请求。"""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    collection: str = Field(min_length=1, description="目标集合")
    query: str | None = Field(default=None, description="查询文本")
    query_vector: list[float] | None = Field(
        default=None, description="可选查询向量"
    )
    mode: RetrievalMode = Field(
        default=RetrievalMode.VECTOR, description="检索模式"
    )
    top_k: int = Field(default=5, ge=1, le=100, description="返回结果数量上限")
    min_score: float | None = Field(
        default=None, ge=0.0, le=1.0, description="最低相关度分数"
    )
    filter: MetadataFilter | None = Field(
        default=None, description="元数据过滤条件"
    )
    allow_degradation: bool = Field(
        default=False, description="是否允许混合检索降级"
    )

    @field_validator("collection")
    @classmethod
    def _validate_collection(cls, value: str) -> str:
        return _require_non_blank(value, "集合名称")

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_blank(value, "查询文本")

    @field_validator("query_vector")
    @classmethod
    def _validate_query_vector(
        cls, value: list[float] | None
    ) -> list[float] | None:
        if value is None:
            return None
        return _validate_vector_values(value, "查询向量")

    @model_validator(mode="after")
    def _validate_mode_inputs(self) -> Self:
        if self.mode in (RetrievalMode.KEYWORD, RetrievalMode.HYBRID):
            if self.query is None:
                raise ValueError(f"{self.mode.value} 检索必须提供 query")
        if (
            self.mode is RetrievalMode.VECTOR
            and self.query is None
            and self.query_vector is None
        ):
            raise ValueError("vector 检索必须提供 query 或 query_vector")
        return self


class RetrievedDocument(BaseModel):
    """检索结果条目。"""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    id: str = Field(min_length=1, description="分块稳定 ID")
    content: str = Field(min_length=1, description="分块内容")
    score: float = Field(ge=0.0, le=1.0, description="归一化相关度分数")
    metadata: MetadataMap = Field(
        default_factory=dict, description="来源与结构化元数据"
    )

    @field_validator("id", "content")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return _require_non_blank(value)


class RetrievalResult(BaseModel):
    """检索结果封装。"""

    model_config = ConfigDict(frozen=True)

    collection: str = Field(min_length=1, description="目标集合")
    requested_mode: RetrievalMode = Field(description="调用方请求模式")
    executed_mode: RetrievalMode = Field(description="实际执行模式")
    degraded: bool = Field(default=False, description="是否发生降级")
    degradation_reason: str | None = Field(
        default=None, description="降级原因"
    )
    items: list[RetrievedDocument] = Field(
        default_factory=list, description="排序后的检索结果"
    )

    @model_validator(mode="after")
    def _validate_degradation(self) -> Self:
        if self.degraded:
            if self.degradation_reason is None or not self.degradation_reason.strip():
                raise ValueError("degraded=True 时 degradation_reason 不能为空")
        else:
            if self.executed_mode is not self.requested_mode:
                raise ValueError("未降级时 executed_mode 必须等于 requested_mode")
            if self.degradation_reason is not None:
                raise ValueError("未降级时 degradation_reason 必须为空")
        return self


class BatchWriteFailure(BaseModel):
    """批量写入失败项。"""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1, description="失败的文档分块 ID")
    category: ErrorCategory = Field(description="失败类别")
    message: str = Field(min_length=1, description="脱敏后的失败原因")

    @field_validator("id", "message")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return _require_non_blank(value)


class BatchWriteReport(BaseModel):
    """批量写入报告。"""

    model_config = ConfigDict(frozen=True)

    collection: str = Field(min_length=1, description="目标集合")
    succeeded: list[str] = Field(
        default_factory=list, description="成功写入的 ID（去重且保持输入顺序）"
    )
    failed: list[BatchWriteFailure] = Field(
        default_factory=list, description="失败项列表"
    )

    @property
    def has_failures(self) -> bool:
        """是否存在失败项。"""
        return bool(self.failed)

    @property
    def partial_failure(self) -> bool:
        """是否同时存在成功项与失败项。"""
        return bool(self.succeeded) and bool(self.failed)

    @model_validator(mode="after")
    def _validate_ids(self) -> Self:
        if any(not item.strip() for item in self.succeeded):
            raise ValueError("succeeded 不能包含空白 ID")
        if len(set(self.succeeded)) != len(self.succeeded):
            raise ValueError("succeeded 不能包含重复 ID")
        failed_ids = [failure.id for failure in self.failed]
        if len(set(failed_ids)) != len(failed_ids):
            raise ValueError("failed 不能包含重复 ID")
        if set(self.succeeded) & set(failed_ids):
            raise ValueError("succeeded 与 failed 的 ID 不能重叠")
        return self


class DeleteResult(BaseModel):
    """删除操作结果。"""

    model_config = ConfigDict(frozen=True)

    collection: str = Field(min_length=1, description="目标集合")
    requested_ids: list[str] = Field(
        default_factory=list, description="按 ID 删除时请求的 ID"
    )
    deleted_ids: list[str] = Field(
        default_factory=list, description="实际删除的 ID"
    )
    deleted_count: int = Field(ge=0, description="实际删除数量")

    @model_validator(mode="after")
    def _validate_delete_ids(self) -> Self:
        if len(set(self.requested_ids)) != len(self.requested_ids):
            raise ValueError("requested_ids 不能包含重复 ID")
        if len(set(self.deleted_ids)) != len(self.deleted_ids):
            raise ValueError("deleted_ids 不能包含重复 ID")
        if self.requested_ids and not set(self.deleted_ids) <= set(
            self.requested_ids
        ):
            raise ValueError("deleted_ids 必须是 requested_ids 的子集")
        return self


class RetrievalPlan(BaseModel):
    """能力协商后的检索执行计划。"""

    model_config = ConfigDict(frozen=True)

    execution: Literal["native", "fusion_fallback"] = Field(
        description="执行方式"
    )
    executed_mode: RetrievalMode = Field(description="实际执行模式")
    degraded: bool = Field(description="是否降级")
    degradation_reason: str | None = Field(
        default=None, description="降级原因"
    )

    @model_validator(mode="after")
    def _validate_plan(self) -> Self:
        if self.execution == "native":
            if self.degraded or self.degradation_reason is not None:
                raise ValueError("native 计划不能标记降级")
        else:
            if not self.degraded:
                raise ValueError("fusion_fallback 计划必须标记 degraded=True")
            if self.degradation_reason is None or not self.degradation_reason.strip():
                raise ValueError("fusion_fallback 计划必须提供 degradation_reason")
        return self
