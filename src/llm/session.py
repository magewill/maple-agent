from __future__ import annotations

import threading
from typing import Protocol, runtime_checkable

from .contracts import SessionState
from .errors import LLMValidationError


@runtime_checkable
class SessionStore(Protocol):
    """可替换的会话状态存储边界。"""

    def load(self, session_id: str) -> SessionState | None:
        """读取会话状态；不存在时返回 None。"""
        ...

    def save(self, state: SessionState) -> None:
        """保存或覆盖会话状态。"""
        ...

    def delete(self, session_id: str) -> None:
        """删除会话状态；不存在时幂等。"""
        ...


def _validate_session_id(session_id: str) -> str:
    normalized = session_id.strip()
    if not normalized:
        raise LLMValidationError("session_id 不能为空白")
    return normalized


class InMemorySessionStore:
    """零外部依赖、线程安全、复制语义的进程内参考会话存储。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, SessionState] = {}

    def load(self, session_id: str) -> SessionState | None:
        key = _validate_session_id(session_id)
        with self._lock:
            state = self._states.get(key)
            return state.model_copy(deep=True) if state is not None else None

    def save(self, state: SessionState) -> None:
        key = _validate_session_id(state.session_id)
        stored = state.model_copy(deep=True)
        if stored.session_id != key:
            stored = stored.model_copy(update={"session_id": key})
        with self._lock:
            self._states[key] = stored

    def delete(self, session_id: str) -> None:
        key = _validate_session_id(session_id)
        with self._lock:
            self._states.pop(key, None)
