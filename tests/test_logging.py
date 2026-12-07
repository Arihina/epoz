"""Контракт единого JSON-логирования (этап P2).

Проверяет то, что нельзя увидеть в бизнес-тестах:

- одна строка stdout = один JSON-объект с обязательными полями;
- request-scoped контекст (`request_id`/`user_id`/`agent_id`) подставляется;
- `event="http.request"` пишется даже на 401 (access-middleware снаружи auth);
- `path` нормализуется (uuid -> {id});
- токены и `Authorization` в лог не попадают.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import sys
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

import logging_setup
from app.core.platform_security import install_internal_auth
from log_context import set_current_agent, set_current_user, set_request_id

TOKEN = "s3cr3t-internal-token-value"


@pytest.fixture()
def json_logs():
    """Включить JSON-форматтер на root logger и вернуть буфер вывода.

    Свой StreamHandler, а не capsys: handler, настраиваемый в fixture, пишет
    в stdout того шага pytest, в котором fixture создана, а не теста.
    """
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    saved_service = logging_setup.SERVICE
    saved_env = logging_setup.ENV

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging_setup.JsonFormatter())
    handler.addFilter(logging_setup.ContextFilter())
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    logging_setup.SERVICE = "epoz"
    logging_setup.ENV = "dev"
    try:
        yield stream
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        logging_setup.SERVICE = saved_service
        logging_setup.ENV = saved_env
        set_request_id(None)
        set_current_user(None)
        set_current_agent(None)


def _records(stream) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines()
            if line.strip()]


def _settings(*, mode: str = "token") -> SimpleNamespace:
    return SimpleNamespace(
        ENV="dev",
        INTERNAL_AUTH_MODE=mode,
        MASTER_INTERNAL_TOKEN=TOKEN if mode == "token" else None,
        public_paths=("/health",),
        AGENT_ID="epoz",
        is_prod=False,
    )


def _get(app: FastAPI, path: str, *, headers: dict | None = None) -> httpx.Response:
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://test") as client:
            return await client.get(path, headers=headers or {})

    return asyncio.run(run())


def _app_with_probe(settings) -> FastAPI:
    app = FastAPI()
    install_internal_auth(app, settings)

    @app.get("/probe")
    async def probe():
        return {"ok": True}

    @app.get("/v1/conversations/{conversation_id}/messages")
    async def messages(conversation_id: str):
        return {"conversation_id": conversation_id}

    return app


def test_json_line_contract(json_logs):
    set_request_id("p2-fmt")
    set_current_user("user-1")
    set_current_agent("epoz")

    logging.getLogger("epoz.test").info(
        "hello",
        extra={"event": "test.event", "status": 200, "optional": None},
    )

    lines = json_logs.getvalue().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["level"] == "info"
    assert rec["service"] == "epoz"
    assert rec["env"] == "dev"
    assert rec["logger"] == "epoz.test"
    assert rec["event"] == "test.event"
    assert rec["message"] == "hello"
    assert rec["status"] == 200
    assert rec["request_id"] == "p2-fmt"
    assert rec["user_id"] == "user-1"
    assert rec["agent_id"] == "epoz"
    assert "optional" not in rec          # None-поля не пишутся
    assert rec["ts"].endswith("Z") and "T" in rec["ts"]


def test_secrets_are_redacted(json_logs):
    logging.getLogger("epoz.test").warning(
        "auth failed",
        extra={
            "event": "auth.test",
            "authorization": "Bearer abcdef123456",
            "token": "super-secret-token",
            "detail": "header Authorization: Bearer abcdef123456",
        },
    )

    rec = _records(json_logs)[-1]
    assert rec["authorization"] == "[redacted]"
    assert rec["token"] == "[redacted]"
    assert "abcdef123456" not in json.dumps(rec)
    assert "super-secret-token" not in json.dumps(rec)


def test_access_log_on_401_has_request_id_and_no_token(json_logs):
    resp = _get(_app_with_probe(_settings()), "/probe", headers={
        "X-Internal-Token": TOKEN,   # без X-User-Id -> 401
        "X-Request-Id": "p2-401",
    })

    assert resp.status_code == 401
    assert resp.headers["x-request-id"] == "p2-401"

    records = _records(json_logs)
    access = [r for r in records if r.get("event") == "http.request"]
    assert access, records
    rec = access[-1]
    assert rec["status"] == 401
    assert rec["request_id"] == "p2-401"
    assert rec["agent_id"] == "epoz"
    assert rec["method"] == "GET"
    assert rec["path"] == "/probe"
    assert "user_id" not in rec           # auth не прошла — пользователя нет
    raw = json.dumps(records)
    assert TOKEN not in raw
    assert "X-Internal-Token" not in raw


def test_access_log_normalizes_path_and_fills_user_id(json_logs):
    user_id = str(uuid4())
    conversation_id = str(uuid4())

    resp = _get(
        _app_with_probe(_settings()),
        f"/v1/conversations/{conversation_id}/messages",
        headers={
            "X-Internal-Token": TOKEN,
            "X-User-Id": user_id,
            "X-Request-Id": "p2-200",
        },
    )

    assert resp.status_code == 200
    rec = [r for r in _records(json_logs)
           if r.get("event") == "http.request"][-1]
    assert rec["status"] == 200
    assert rec["path"] == "/v1/conversations/{id}/messages"
    assert rec["user_id"] == user_id
    assert rec["agent_id"] == "epoz"
    assert rec["bytes_out"] > 0
    assert rec["duration_ms"] >= 0


def test_setup_logging_contract():
    """setup_logging: JSON в stdout, service/env из параметров, uvicorn молчит."""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    saved_service = logging_setup.SERVICE
    saved_env = logging_setup.ENV
    try:
        logging_setup.setup_logging(
            service="epoz", log_level="debug", env="prod")

        handlers = [h for h in root.handlers
                    if isinstance(h, logging.StreamHandler)]
        assert len(handlers) == 1
        handler = handlers[0]
        assert isinstance(handler.formatter, logging_setup.JsonFormatter)
        assert handler.stream is sys.stdout
        assert root.level == logging.DEBUG

        record = logging.LogRecord(
            "epoz.test", logging.INFO, __file__, 1, "hello", (), None)
        payload = json.loads(handler.formatter.format(record))
        assert payload["service"] == "epoz"
        assert payload["env"] == "prod"
        assert "event" not in payload

        assert logging.getLogger("uvicorn.access").disabled is True
        for name in ("httpx", "httpcore", "urllib3", "asyncio",
                     "python_multipart"):
            assert logging.getLogger(name).level == logging.WARNING
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        logging_setup.SERVICE = saved_service
        logging_setup.ENV = saved_env
