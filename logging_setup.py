"""Единый JSON-формат логов (адаптация logging_setup.py из master_node).

Одна строка = один JSON-объект в stdout. Контракт записи:

    ts          ISO-8601 UTC, миллисекунды, суффикс Z
    level       debug | info | warning | error | critical
    service     id агента из реестра мастера (epoz)
    env         dev | prod
    logger      имя python-логгера
    event       тип события: http.request | llm.call | retrieval.search | ...
    message     короткое описание для человека
    request_id  сквозной id запроса (X-Request-Id)
    user_id     проверенный sub пользователя (из X-User-Id)
    agent_id    собственный id агента

Плюс поля конкретного события. `None`-поля не пишутся.

Секреты не попадают в лог: чувствительные ключи `extra` редактируются, а
Bearer/токен-подобные значения в тексте маскируются. Это страховка, а не
разрешение логировать тела запросов/ответов и тексты сообщений.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone

from log_context import current_agent_id, current_request_id, current_user_id

# Перезаписываются в setup_logging; нужны, если запись сделана до него.
SERVICE = "epoz"
ENV = "dev"

_STANDARD_ATTRS = frozenset({
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "taskName", "message", "asctime",
})

_SENSITIVE_KEYS = frozenset({
    "token", "authorization", "x-internal-token", "x-master-assertion",
    "password", "secret", "api_key", "cookie", "set-cookie",
})

_SECRET_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)(x-internal-token\s*[:=]\s*)\S+"),
    re.compile(r"(?i)((?:token|secret|password|api[_-]?key)\s*[:=]\s*)\S+"),
)

_MAX_EXC_CHARS = 8000


def _iso(created: float) -> str:
    return (datetime.fromtimestamp(created, tz=timezone.utc)
            .isoformat(timespec="milliseconds").replace("+00:00", "Z"))


def _redact_text(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(r"\1[redacted]", text)
    return text


def _jsonable(value):
    """Привести значение extra к JSON-совместимому виду."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [_jsonable(v) for v in sorted(value, key=str)]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return str(value)


class JsonFormatter(logging.Formatter):
    """Форматтер: базовые поля + всё, что передано через `extra`."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": _iso(record.created),
            "level": record.levelname.lower(),
            "service": getattr(record, "service", SERVICE),
            "env": getattr(record, "env", ENV),
            "logger": record.name,
            "message": _redact_text(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key in _STANDARD_ATTRS or key in ("service", "env"):
                continue
            if key.startswith("_"):
                continue
            if key.lower() in _SENSITIVE_KEYS:
                value = "[redacted]"
            elif isinstance(value, str):
                value = _redact_text(value)
            payload[key] = _jsonable(value)
        if record.exc_info:
            exc_type, exc, _ = record.exc_info
            payload["error"] = {
                "type": exc_type.__name__ if exc_type else "Exception",
                "message": _redact_text(str(exc))[:1000] if exc else "",
            }
            if record.exc_text is None:
                record.exc_text = self.formatException(record.exc_info)
            payload["exc"] = _redact_text(record.exc_text)[:_MAX_EXC_CHARS]
        payload = {k: v for k, v in payload.items() if v is not None}
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class ContextFilter(logging.Filter):
    """Подставить request-scoped поля в каждую запись.

    Явно переданное через `extra` значение не перетирается.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        for field, getter in (
            ("request_id", current_request_id),
            ("user_id", current_user_id),
            ("agent_id", current_agent_id),
        ):
            if getattr(record, field, None) is None:
                value = getter()
                if value is not None:
                    setattr(record, field, value)
        return True


def setup_logging(service: str, log_level: str = "INFO",
                  env: str = "dev") -> None:
    """Настроить корневой логгер на JSON в stdout. Идемпотентно.

    stdout, а не файл: процесс запускается через `nohup ... >> <agent>.log`
    (или systemd), и файл/ротация — забота запуска, а формат — приложения.
    """
    global SERVICE, ENV
    SERVICE = service
    ENV = env

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(ContextFilter())
    root.addHandler(handler)
    root.setLevel(getattr(logging, str(log_level or "INFO").upper(),
                          logging.INFO))

    for name in ("httpx", "httpcore", "urllib3", "asyncio",
                 "python_multipart"):
        logging.getLogger(name).setLevel(logging.WARNING)

    # Access-лог у нас свой (RequestContextMiddleware), дубль uvicorn не нужен.
    access = logging.getLogger("uvicorn.access")
    access.disabled = True
    access.propagate = False
