"""Проверка grounding: как модель отвечает, есть ли ответ в базе, и что в «Источниках».

ВНИМАНИЕ: скрипт устарел. Он написан под старую сигнатуру
`stream_answer(question, history)` и с текущим `app/core/llm.py`
(`build(...)` + `stream_answer(prompt, options)`) не запускается. Оставлен
как исторический пример; оценка качества retrieval — `eval/evaluate.py`,
grounding проверяется живыми запросами к API.

Требует: поднятый Qdrant с проиндексированной коллекцией, Ollama, модели в кэше.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.llm import stream_answer  # noqa: E402

QUERIES = [
    "что такое НМЦ",                                          # глоссарий — должен ответить и сослаться
    "минимальный срок подачи заявок на участие в закупке",     # есть в положении — должен ответить с источником
    "какой штраф за опоздание на заседание закупочной комиссии",  # НЕТ в положении — должен честно сказать «не найдено»
    "требования к поставщикам офисной мебели",                 # НЕТ в положении — должен честно сказать «не найдено»
]


def ask(question: str, history: list[tuple[str, str]] | None = None) -> tuple[str, list[str] | None, list | None]:
    answer = ""
    used: list[str] | None = None
    docs = None
    for token, used_src, d, _usage in stream_answer(question, history or []):
        if d is not None:
            docs = d
        if token:
            answer += token
        if used_src is not None:
            used = used_src
    return answer, used, docs


def main() -> None:
    for q in QUERIES:
        answer, used, docs = ask(q)
        print("=" * 78)
        print("ВОПРОС :", q)
        print(f"НАЙДЕНО: {len(docs) if docs else 0} чанков")
        print("ОТВЕТ  :", answer.strip())
        print("ИСТОЧНИКИ:", ", ".join(used) if used else "—")
        print()

    print("#" * 78)
    print("МНОГОХОДОВЫЙ ПРИМЕР (#6 query rewriting)")
    first_q = "какой минимальный срок подачи заявок на конкурс"
    a1, _, _ = ask(first_q)
    print("Q1:", first_q)
    print("A1:", a1.strip()[:250], "...")
    print()
    a2, _, _ = ask("а для аукциона?", [("user", first_q), ("assistant", a1)])
    print("Q2: а для аукциона?")
    print("A2:", a2.strip())


if __name__ == "__main__":
    main()
