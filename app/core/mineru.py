from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx

from app.core.config import settings

logger = logging.getLogger("epoz.mineru")


class MinerUError(Exception):
    """MinerU недоступен или вернул ошибку/неожиданный формат ответа."""


def _log_call(
    *,
    started: float,
    bytes_in: int,
    status: str,
    http_status: int | None = None,
    error_kind: str | None = None,
) -> None:
    """Одна структурная запись на вызов MinerU: без имени файла и его тела."""
    extra = {
        "event": "mineru.call",
        "backend": settings.MINERU_BACKEND,
        "status": status,
        "bytes_in": bytes_in,
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    if http_status is not None:
        extra["http_status"] = http_status
    if error_kind is not None:
        extra["error_kind"] = error_kind
    if status == "ok":
        logger.info("mineru parse", extra=extra)
    else:
        logger.warning("mineru parse failed", extra=extra)


async def is_available() -> bool:
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{settings.MINERU_API_URL}/openapi.json")
        return resp.status_code == 200
    except httpx.RequestError:
        return False


async def parse_document(
    filename: str,
    content: bytes,
    mime_type: str | None = None,
) -> str:
    files = {"files": (filename, content,
                       mime_type or "application/octet-stream")}
    data = {
        "backend": settings.MINERU_BACKEND,
        "lang_list": settings.MINERU_LANG,
        "parse_method": "auto",
        "formula_enable": "true",
        "table_enable": "true",
        "return_md": "true",
    }

    started = time.perf_counter()
    bytes_in = len(content)

    try:
        async with httpx.AsyncClient(timeout=settings.MINERU_TIMEOUT_SECONDS) as client:
            resp = await client.post(
                f"{settings.MINERU_API_URL}/file_parse",
                files=files,
                data=data,
            )
    except httpx.RequestError as e:
        _log_call(started=started, bytes_in=bytes_in, status="error",
                  error_kind=type(e).__name__)
        raise MinerUError(
            f"MinerU недоступен по {settings.MINERU_API_URL}: {e}") from e

    if resp.status_code != 200:
        _log_call(started=started, bytes_in=bytes_in, status="error",
                  http_status=resp.status_code, error_kind="http_error")
        raise MinerUError(
            f"MinerU вернул {resp.status_code}: {resp.text[:500]}")

    try:
        payload = resp.json()
    except ValueError as e:
        _log_call(started=started, bytes_in=bytes_in, status="error",
                  http_status=resp.status_code, error_kind="invalid_json")
        raise MinerUError(f"MinerU вернул не-JSON: {resp.text[:500]}") from e

    results = payload.get("results") or {}
    if not results:
        _log_call(started=started, bytes_in=bytes_in, status="error",
                  http_status=resp.status_code, error_kind="empty_results")
        raise MinerUError(f"MinerU не вернул results: {payload}")

    stem = Path(filename).stem
    entry = results.get(stem) or next(iter(results.values()))

    md_content = entry.get("md_content")
    if md_content is None:
        _log_call(started=started, bytes_in=bytes_in, status="error",
                  http_status=resp.status_code, error_kind="no_content")
        raise MinerUError(f"В ответе MinerU нет md_content: {entry}")

    _log_call(started=started, bytes_in=bytes_in, status="ok",
              http_status=resp.status_code)
    return md_content
