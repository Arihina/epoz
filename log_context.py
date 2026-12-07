"""Request-scoped контекст для логов. Копия подхода master_node.

contextvars, а не глобальные переменные: один процесс обслуживает запросы
конкурентно, и `request_id`/`user_id` должны быть свои у каждой задачи.
Значения проставляются:

* `request_id` — access-middleware (`RequestContextMiddleware`), из
  `X-Request-Id` или сгенерированный;
* `user_id` — проверка внутренней аутентификации, после валидации `X-User-Id`;
* `agent_id` — конфиг агента (`AGENT_ID`), одинаковый для всех записей.

`ContextFilter` из `logging_setup.py` подставляет их в каждую запись,
поэтому внутренним вызовам (LLM, Qdrant, MinerU) не нужно передавать
контекст руками.
"""

from __future__ import annotations

import contextvars

_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tidi_request_id", default=None)
_user_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tidi_user_id", default=None)
_agent_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tidi_agent_id", default=None)


def current_request_id() -> str | None:
    return _request_id_var.get()


def current_user_id() -> str | None:
    return _user_id_var.get()


def current_agent_id() -> str | None:
    return _agent_id_var.get()


def set_request_id(value: str | None) -> None:
    _request_id_var.set(value)


def set_current_user(value: str | None) -> None:
    _user_id_var.set(value)


def set_current_agent(value: str | None) -> None:
    _agent_id_var.set(value)
