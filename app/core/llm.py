from __future__ import annotations
import logging
import re
import time
from typing import Generator

import ollama

from app.core.retrieval import retrieve, lookup_glossary, expand_query, DocResult
from app.core.config import settings
from app.core.tokens import make_counter
from app.core.context import build_prompt, build_generation_prompt

OLLAMA_HOST = settings.OLLAMA_HOST
OLLAMA_MODEL = settings.OLLAMA_MODEL

logger = logging.getLogger("epoz.llm")

_client = ollama.Client(host=OLLAMA_HOST)

_counter = None


def get_counter():
    """Счётчик токенов создаётся лениво: загрузка токенайзера не должна
    блокировать старт приложения."""
    global _counter
    if _counter is None:
        _counter = make_counter(settings.TOKENIZER_REPO)
    return _counter


_SMALL_TALK_PATTERNS = (
    "привет", "здравств", "как тебя", "кто ты",
    "кто я", "как меня зовут", "меня зовут",
    "hello", "hi",
)


def is_small_talk(text: str) -> bool:
    lower = text.lower()
    return any(p in lower for p in _SMALL_TALK_PATTERNS)


def _format_history(history: list[tuple[str, str]], max_turns: int = 10) -> str:
    recent = history[-(max_turns * 2):]
    lines = []
    for role, text in recent:
        label = "Пользователь" if role == "user" else "Ассистент"
        lines.append(f"{label}: {text}")
    return "\n".join(lines)


def _instructions_block(instructions: str | None) -> str:
    if not instructions or not instructions.strip():
        return ""
    return f"\nДополнительные инструкции пользователя:\n{instructions.strip()}\n"


def _general_prompt(
    history: list[tuple[str, str]],
    question: str,
    instructions: str | None = None,
) -> str:
    return f"""Ты русскоязычный AI ассистент.
Отвечай ТОЛЬКО на русском языке.
Это общий вопрос, не связанный с документами.
Отвечай свободно, как обычный ассистент.
Источники указывать НЕ НУЖНО.
{_instructions_block(instructions)}
Предыдущий диалог:
{_format_history(history)}

Вопрос пользователя:
{question}

Ответ:""".strip()


_STOPWORDS = frozenset({
    "и", "в", "во", "не", "на", "по", "с", "со", "к", "ко", "о", "об", "от", "до",
    "из", "за", "для", "при", "как", "что", "это", "этот", "эта", "или", "а", "но",
    "да", "же", "бы", "то", "так", "уже", "ещё", "если", "также", "который",
    "которая", "которое", "которые", "все", "весь", "вся", "всё", "более", "менее",
    "без", "под", "над", "у", "которых",
})


def _tokenize(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def find_used_sources(answer: str, docs: list[DocResult]) -> list[str]:
    """Источники, реально использованные в ответе: пересечение слов ответа и чанка
    (без стоп-слов, порог по доле покрытия, а не по абсолютному числу слов)."""
    answer_words = {w for w in _tokenize(answer) if w not in _STOPWORDS and len(w) > 2}
    if not answer_words:
        return []

    scored: list[tuple[str, float]] = []
    for doc in docs:
        doc_words = [w for w in _tokenize(doc["text"]) if w not in _STOPWORDS and len(w) > 2]
        if not doc_words:
            continue
        overlap = len(answer_words & set(doc_words))
        fraction = overlap / len(doc_words)
        if overlap >= 3 and fraction >= 0.1:
            scored.append((doc["source"], fraction))

    used: list[str] = []
    seen: set[str] = set()
    for src, _ in sorted(scored, key=lambda x: -x[1]):
        if src not in seen:
            seen.add(src)
            used.append(src)
    return used


_REWRITE_PROMPT = """Ты готовишь поисковый запрос для поиска по Единому положению о закупках Госкорпорации «Ростех».
Учитывая диалог, перепиши последний вопрос пользователя в самостоятельный поисковый запрос:
- раскрой местоимения и эллипсис («это», «он», «а какие сроки») через контекст;
- замени аббревиатуры на расшифровки, где знаешь;
- верни ТОЛЬКО поисковый запрос, без пояснений и кавычек.

Диалог:
{history}

Последний вопрос:
{question}

Поисковый запрос:"""


def _rewrite_query(question: str, history: list[tuple[str, str]]) -> str:
    """Переписать вопрос в самостоятельный поисковый запрос с учётом истории."""
    if not history:
        return question
    prompt = _REWRITE_PROMPT.format(
        history=_format_history(history),
        question=question,
    )
    started = time.perf_counter()
    try:
        resp = _client.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=False,
        )
        rewritten = (resp.get("message", {}).get("content") or "").strip()
        logger.info(
            "llm query rewrite",
            extra={
                "event": "llm.call",
                "model": OLLAMA_MODEL,
                "operation": "rewrite",
                "status": "ok",
                "duration_ms": round(
                    (time.perf_counter() - started) * 1000, 1),
            },
        )
        return rewritten or question
    except Exception as exc:
        logger.warning(
            "llm query rewrite failed",
            extra={
                "event": "llm.call",
                "model": OLLAMA_MODEL,
                "operation": "rewrite",
                "status": "error",
                "error_kind": type(exc).__name__,
                "detail": str(exc)[:300],
                "duration_ms": round(
                    (time.perf_counter() - started) * 1000, 1),
            },
        )
        return question


def build(question, history, instructions, documents):
    """Ретрив по ЕПоЗ + сборка промпта с учётом контекстного окна.

    Возвращает (prompt, sources, retrieved). ContextOverflow не перехватывается
    здесь — его ловит транспортный слой и превращает в 413.
    Small-talk без документа идёт по общему промпту, без бюджета.
    """
    if not documents and is_small_talk(question):
        return _general_prompt(history, question, instructions), None, None

    counter = get_counter()
    search_query = _rewrite_query(question, history) if settings.QUERY_REWRITE else question
    retrieved = retrieve(expand_query(search_query))
    glossary_hits = lookup_glossary(question)
    if glossary_hits:
        retrieved = glossary_hits + retrieved

    built = build_prompt(
        question=question,
        instructions=instructions,
        history=history,
        retrieved=retrieved,
        documents=documents,
        counter=counter,
        num_ctx=settings.CONTEXT_WINDOW,
        reserve_output=settings.RESERVE_OUTPUT_TOKENS,
        safety=settings.CONTEXT_SAFETY_TOKENS,
        history_min_tokens=settings.HISTORY_MIN_TOKENS,
        overflow=settings.DOCUMENT_OVERFLOW,
    )
    logger.info(
        "prompt built",
        extra={
            "event": "prompt.build",
            "num_ctx": built.stats.num_ctx,
            "prompt_tokens": built.stats.prompt_tokens,
            "reserved_output": built.stats.reserved_output,
            "documents": built.stats.documents,
            "truncated": built.stats.truncated,
            "document_tokens": built.stats.document_tokens,
            "history_kept": built.stats.history_kept,
            "history_total": built.stats.history_total,
            "history_budget": built.stats.history_budget,
            "counter": built.stats.counter,
        },
    )
    return built.prompt, built.sources, retrieved


def stream_answer(
    prompt: str,
    options: dict | None = None,
) -> Generator[tuple[str, dict | None], None, None]:
    """LLM-стрим по готовому промпту. Yields (token, usage).

    `event="llm.call"` пишется по завершении стрима (в т.ч. при обрыве
    клиентом) и не содержит ни промпта, ни ответа — только тайминги, модель
    и usage.
    """
    started = time.perf_counter()
    prompt_tokens = 0
    completion_tokens = 0
    status = "ok"
    error_kind: str | None = None
    try:
        stream = _client.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            options=options or None,
        )
        for chunk in stream:
            token: str = chunk["message"]["content"]
            if token:
                yield token, None
            if chunk.get("done"):
                prompt_tokens = chunk.get("prompt_eval_count", 0) or 0
                completion_tokens = chunk.get("eval_count", 0) or 0

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        yield "", usage
    except GeneratorExit:
        status = "cancelled"
        raise
    except Exception as exc:
        status = "error"
        error_kind = type(exc).__name__
        raise
    finally:
        extra = {
            "event": "llm.call",
            "model": OLLAMA_MODEL,
            "operation": "chat",
            "status": status,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        if error_kind is not None:
            extra["error_kind"] = error_kind
        logger.info("llm call finished", extra=extra)


def generate_document_markdown(template_markdown, template_filename, instructions, options=None):
    """Заполнить шаблон по ЕПоЗ: ретрив + промпт + нестрим-генерация."""
    counter = get_counter()
    query = instructions or template_filename
    retrieved = retrieve(expand_query(query))
    glossary_hits = lookup_glossary(query)
    if glossary_hits:
        retrieved = glossary_hits + retrieved

    prompt = build_generation_prompt(
        template_markdown=template_markdown,
        instructions=instructions,
        retrieved=retrieved,
        counter=counter,
        num_ctx=settings.CONTEXT_WINDOW,
        reserve_output=settings.RESERVE_OUTPUT_TOKENS,
        safety=settings.CONTEXT_SAFETY_TOKENS,
    )

    answer = ""
    for token, usage in stream_answer(prompt, options):
        if token:
            answer += token
    return answer
