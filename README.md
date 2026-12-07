# epoz — RAG-ассистент по ЕПоЗ

Сервис-агент платформы TIDI: отвечает на вопросы по Единому положению о
закупках Госкорпорации «Ростех», умеет работать с приложенными пользователем
документами и генерировать документы по шаблону.

Стек: FastAPI + PostgreSQL 16 + Qdrant (BGE-M3 dense+sparse) + Ollama +
MinerU (OCR/парсинг документов). Наружу отдаёт две OpenAI-совместимые формы
(`/v1/chat/completions`, `/v1/responses`) и платформенные расширения
(чаты, файлы, сгенерированные документы).

## Архитектура

```
клиент / фронт
      │  (X-Internal-Token, X-User-Id, X-Request-Id)
      ▼
master_node  ──proxy──▶  epoz (FastAPI, 127.0.0.1:8001)
                           ├── PostgreSQL 16            чаты, сообщения, файлы, артефакты
                           ├── Qdrant rag_docs_hybrid   dense + sparse, RRF
                           ├── Ollama                    генерация (OLLAMA_MODEL)
                           └── MinerU /file_parse        PDF/DOCX/… → markdown
```

- **Модели загружаются лениво** — при первом поисковом запросе, а не на старте:
  `/health` не трогает GPU, а `reload` в dev не создаёт вторую копию моделей.
- **Обработка файлов и генерация документов — фоновые задачи процесса**
  (`asyncio`, отдельные семафоры по 2 задачи для MinerU и для генерации). На
  старте «зависшие» `processing` возвращаются в `pending` и перезапускаются
  (reaper), поэтому после рестарта работа не теряется.
- **Схему БД ведёт только Alembic** — приложение не создаёт таблицы.
- **Логи — JSON Lines в stdout** (единый формат платформы, см. «Логирование»).

## Быстрый старт

### 1. Зависимости

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Нужны также:

- **Ollama** — `curl -fsSl https://ollama.com/install.sh | sh`, затем модель из
  `OLLAMA_MODEL`, например `ollama pull qwen3:8b` (в проде модель крупнее);
- **Docker + Docker Compose** — для PostgreSQL, Qdrant и MinerU;
- **pandoc** — только для генерации DOCX: `sudo apt install pandoc`
  (`pypandoc` вызывает системный `pandoc`);
- **кэш HuggingFace** — модели `BAAI/bge-m3` и `BAAI/bge-reranker-v2-m3`.
  При `EMBED_LOCAL_FILES_ONLY=true` их нужно скачать заранее:
  ```bash
  huggingface-cli download BAAI/bge-m3
  huggingface-cli download BAAI/bge-reranker-v2-m3
  ```

### 2. `.env`

Создайте `.env` в корне (файл в `.gitignore`). Минимум:

```env
ENV=dev
LOG_LEVEL=INFO

DB_HOST=localhost
DB_PORT=5433
DB_USER=postgres
DB_PASSWORD=postgres
DB_NAME=epoz_db

EMBED_MODEL=BAAI/bge-m3
OLLAMA_MODEL=qwen3:8b
OLLAMA_HOST=http://localhost:11434

MINERU_API_URL=http://127.0.0.1:8010

# внутренняя аутентификация master -> агент
INTERNAL_AUTH_MODE=token
MASTER_INTERNAL_TOKEN=<тот же секрет, что у мастера для epoz>
AGENT_ID=epoz
PUBLIC_PATHS=/health
```

Полный список параметров и значений по умолчанию — в разделе
«Конфигурация».

### 3. Инфраструктура

```bash
docker compose up -d --build
docker compose ps
```

Поднимаются:

| Сервис | Образ / сборка | Порт | Назначение |
|---|---|---|---|
| `db` | `postgres:16-alpine`, БД `epoz_db` | `5433→5432` | PostgreSQL |
| `qdrant` | `qdrant/qdrant:v1.19.1` | `6336→6333` | векторная БД |
| `mineru` | локальный `mineru/Dockerfile` (CPU) | `127.0.0.1:8010` | парсинг документов |

MinerU — самая тяжёлая сборка: модели `mineru[core,pipeline]==2.7.6`
скачиваются при сборке образа. Для GPU пересоберите с
`--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124` (версия
CUDA должна быть не новее драйвера хоста). На проде MinerU — общий сервис
платформы; тогда `MINERU_API_URL` указывает на него, а локальный контейнер
не нужен.

### 4. Миграции и индекс

```bash
alembic upgrade head

python create_collection_hybrid.py \
    --input_dir ./EPoZ_data \
    --collection rag_docs_hybrid \
    --reset
```

Индексация читает результаты MinerU (`*_content_list_v2.json`, при
отсутствии — `*_model.json` / `*_content_list.json`) из
`EPoZ_data/<документ>/office/`, режет на юниты и пишет в Qdrant два
вектора: `dense` (1024, cosine) и `sparse` (лексические веса BGE-M3).
Если коллекция создана старой версией скрипта (только `dense`),
индексация остановится с подсказкой пересоздать её через `--reset`.

Полезные аргументы: `--qdrant_url`, `--model`, `--device`,
`--chunk_size` (символы, по умолчанию 800), `--chunk_overlap` (80),
`--batch_size`, `--max_length`, `--local_files_only`.

### 5. Запуск

```bash
# канонический способ: JSON-логи + reload только при ENV != prod
python main.py
```

Сервис слушает `http://127.0.0.1:8001`. Проверка:

```bash
curl -s http://127.0.0.1:8001/health
# {"status":"ok"}
```

`uvicorn main:app --host 127.0.0.1 --port 8001` тоже работает, но **не даёт
единого JSON-потока**: uvicorn CLI настраивает собственные логгеры
(`uvicorn`/`uvicorn.error`) до импорта приложения, и они пишут текстовые
строки в stderr в обход корневого JSON-логгера (`setup_logging` отключает
только `uvicorn.access`). Для сбора логов в Loki запускайте `python main.py`
(см. «Логирование»).

TLS приложение не терминирует: снаружи его закрывает master/nginx.
`workers` держите равным 1 — модели и фоновые задачи не рассчитаны на
несколько процессов (см. «Известные ограничения»).

## Конфигурация

Все параметры читаются `app/core/config.py` (`pydantic-settings`) из
переменных окружения и `.env`. Обязательные (без значения по умолчанию):
`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`, `EMBED_MODEL`,
`OLLAMA_MODEL`, `MINERU_API_URL`; при `INTERNAL_AUTH_MODE=token` —
`MASTER_INTERNAL_TOKEN`.

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `ENV` | `dev` | `dev` / `prod` (`production` тоже считается prod). В prod: без `/docs`, без reload, запрещён `INTERNAL_AUTH_MODE=off`, токен ≥ 32 символов |
| `LOG_LEVEL` | `INFO` | уровень root-логгера (`DEBUG`, `INFO`, `WARNING`, …) |
| `INTERNAL_AUTH_MODE` | `token` | `token` / `off` / `assertion` (assertion пока не реализован) |
| `MASTER_INTERNAL_TOKEN` | — | общий секрет master→epoz (`X-Internal-Token`) |
| `MASTER_ASSERTION_PUBLIC_KEY` | — | ключ для будущего режима `assertion`; в `assertion` обязателен, но проверка подписи ещё не реализована |
| `PUBLIC_PATHS` | `/health` | пути без авторизации, точное совпадение, через запятую |
| `AGENT_ID` | `epoz` | `agent_id` в логах; в реестре мастера — `epoz` |
| `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME` | — | PostgreSQL |
| `EMBED_MODEL` | — | модель эмбеддингов, должна совпадать с проиндексированной в Qdrant |
| `OLLAMA_MODEL` | — | модель генерации |
| `OLLAMA_HOST` | `http://localhost:11434` | адрес Ollama |
| `EMBED_DEVICE` | `cpu` | `cpu` / `cuda` / `cuda:0` / `mps` |
| `EMBED_LOCAL_FILES_ONLY` | `false` | брать модели только из локального кэша HF |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | cross-encoder |
| `RERANK_ENABLED` | `true` | `false` — только RRF, без переранжирования |
| `RERANK_ALPHA` | `0.5` | вес cross-encoder в смеси с RRF (0…1) |
| `RETRIEVAL_THRESHOLD` | `0.35` | порог cosine для dense-префетча |
| `QUERY_REWRITE` | `true` | переписывать вопрос через LLM при наличии истории |
| `QDRANT_HOST` | `localhost` | Qdrant |
| `QDRANT_PORT` | `6336` | Qdrant |
| `QDRANT_COLLECTION` | `rag_docs_hybrid` | коллекция ЕПоЗ |
| `MINERU_API_URL` | — | базовый URL MinerU |
| `MINERU_BACKEND` | `pipeline` | бэкенд MinerU |
| `MINERU_LANG` | `cyrillic` | язык распознавания |
| `MINERU_TIMEOUT_SECONDS` | `600` | таймаут запроса к MinerU |
| `MAX_ATTACHED_FILES` | `5` | максимум файлов в одном запросе |
| `CONTEXT_WINDOW` | `32768` | окно модели в токенах |
| `RESERVE_OUTPUT_TOKENS` | `4096` | резерв под ответ |
| `CONTEXT_SAFETY_TOKENS` | `128` | технический запас |
| `HISTORY_MIN_TOKENS` | `2048` | минимум бюджета под историю (если она есть) |
| `TOKENIZER_REPO` | — | HF-репозиторий токенайзера модели; без него — эвристический счётчик |
| `DOCUMENT_OVERFLOW` | `truncate` | `truncate` — обрезать документ и пометить; `strict` — `413` |
| `HISTORY_LIMIT` | `10` | сколько последних сообщений чата подтягивать в `/v1/responses` с `conversation_id` |

Не настраиваются через env (константы кода):

- `MAX_UPLOAD_BYTES` — 25 МиБ (`app/api/files.py`);
- параллелизм MinerU и генерации документов — по 2 задачи
  (`_mineru_semaphore`, `_gen_semaphore`).

## Аутентификация и заголовки

Пользователями сервис не управляет: это делает платформа (master + Keycloak).
epoz доверяет внутреннему трафику и **обязан быть закрыт снаружи в обход
мастера**.

Каждый запрос, кроме путей из `PUBLIC_PATHS`, требует два заголовка:

```
X-Internal-Token: <per-agent секрет master → epoz>
X-User-Id: 11111111-1111-1111-1111-111111111111
```

- `X-Internal-Token` сравнивается с `MASTER_INTERNAL_TOKEN` через
  `hmac.compare_digest`. В режиме `token` без него или с неверным — `401`.
- `X-User-Id` должен быть валидным UUID; он задаёт скоуп всех данных
  (`user_id` в БД). Проверенный `user_id` попадает в `request.state` и в
  `ContextVar` для логов.
- `X-Request-Id` (опционально) — сквозной id запроса: принимается, если
  соответствует `^[A-Za-z0-9._:-]{1,128}$`, иначе генерируется новый.
  Всегда возвращается в ответе тем же заголовком и пишется в логи.
- Необязательный `Authorization` сервис не читает и не проверяет; JWT
  валидирует мастер.

Режимы `INTERNAL_AUTH_MODE`:

| Режим | Поведение |
|---|---|
| `token` | проверяется `X-Internal-Token` + валидный `X-User-Id` (по умолчанию) |
| `off` | токен не проверяется, но `X-User-Id` всё ещё обязателен и валидируется. Только для локальной разработки; при `ENV=prod` конфиг не загрузится |
| `assertion` | зарезервирован под подписанный assertion; пока всегда `401` (fail-closed) |

Fail-closed проверка конфигурации при старте: в `token` без
`MASTER_INTERNAL_TOKEN` (или с токеном короче 32 символов в prod) сервис не
запустится; `off` в prod запрещён.

| Ситуация | Код |
|---|---|
| Нет/неверный `X-Internal-Token` | `401` |
| Нет `X-User-Id` или это не UUID | `401` |
| `INTERNAL_AUTH_MODE=assertion` | `401` |
| Чужой или несуществующий ресурс (чат, сообщение, файл, документ) | `404` |

`404` для чужих объектов выбран сознательно: сервис не подтверждает их
существование. В prod `/docs`, `/redoc`, `/openapi.json` отключены.

## Логирование

Единый формат платформы: **одна строка stdout = один JSON-объект**
(JSON Lines). Контракт и стек сбора описаны в
`master_node/docs/logging.md`; здесь — как это устроено в epoz.

```json
{"ts":"2026-12-07T10:32:45.461Z","level":"info","service":"epoz","env":"prod","logger":"epoz.access","message":"http request","event":"http.request","request_id":"p2-epoz-live","method":"GET","path":"/health","status":200,"duration_ms":0.3,"bytes_out":15,"agent_id":"epoz"}
```

Обязательные поля: `ts` (ISO-8601 UTC, мс, `Z`), `level`, `service`
(= `AGENT_ID`), `env`, `logger`, `event`, `message`; при наличии —
`request_id`, `user_id`, `agent_id`. `None`-поля не пишутся, поля события
добавляются сверху. Служебные строки старта/остановки uvicorn идут через
`logger=uvicorn.error` и могут не иметь `event` — это сообщения фреймворка;
все записи кода epoz `event` содержат.

События epoz:

| `event` | Где | Поля |
|---|---|---|
| `http.request` | access-middleware | `method`, `path` (uuid → `{id}`), `status`, `duration_ms`, `bytes_out`, `user_id`, `agent_id` |
| `llm.call` | `app/core/llm.py` | `model`, `operation` (`chat`/`rewrite`), `status`, `duration_ms`, `prompt_tokens`, `completion_tokens`, `error_kind` |
| `prompt.build` | `app/core/llm.py` | `num_ctx`, `prompt_tokens`, `documents`, `truncated`, `document_tokens`, `history_*`, `counter` |
| `retrieval.done` | `app/core/retrieval.py` | `collection`, `top_k`, `candidates`, `results`, `rerank`, `duration_ms` |
| `qdrant.search` | `app/core/retrieval.py` | `collection`, `limit`, `candidates`, `sparse`, `embed_ms`, `duration_ms`, `status` |
| `embed.call` / `embed.load` / `rerank.load` | `app/core/retrieval.py` | `model`, `device`, `status`, `duration_ms` |
| `mineru.call` | `app/core/mineru.py` | `backend`, `status`, `bytes_in`, `http_status`, `duration_ms` |
| `glossary.load` / `tokenizer.fallback` / `auth.config` / `startup.reaper` | соответствующие модули | диагностические поля |

`request_id`/`user_id`/`agent_id` подставляет `ContextFilter` из
`log_context.py` в каждую запись, поэтому внутренним вызовам не нужно
передавать их руками. Секреты (`X-Internal-Token`, `X-Master-Assertion`,
`Authorization`, `Cookie`, `token`/`password`/`secret`/`api_key`) в логи не
пишутся; форматтер дополнительно редактирует такие ключи и маскирует
`Bearer …` в тексте. Тела запросов/ответов и тексты сообщений не логируются
by design.

Запуск со сбором логов (Promtail уже читает `TIDI_LOG_DIR` и берёт
`service`/`agent_id`/`event` из записи):

```bash
nohup python main.py >> "${TIDI_LOG_DIR:-/var/log/tidi}/epoz.log" 2>&1 &
```

`LOG_LEVEL` управляет уровнем; `uvicorn.access` принудительно отключён,
`httpx`/`httpcore`/`urllib3`/`asyncio`/`python_multipart` — WARNING.
Контракт логов (формат, редактирование секретов, access-лог на 401)
закреплён тестами `tests/test_logging.py`.

## База данных

PostgreSQL 16; в compose — БД `epoz_db`, порт `5433`. Подключение задаётся
`DB_*` в `.env`, миграции — Alembic:

```bash
alembic upgrade head      # применить
alembic current           # текущая ревизия
```

Схема (все id сущностей — UUID, генерируются приложением; исключение —
`message_feedback.id`, SERIAL):

```
conversations
├── id          UUID PK
├── user_id     UUID NOT NULL, index          владелец
├── title       VARCHAR(255) NULL              подставляется из первого вопроса
├── created_at / updated_at TIMESTAMPTZ

chat_messages
├── id                 UUID PK; у ответа совпадает с суффиксом
│                      "chatcmpl-"/"resp_" и с id в feedback/sources
├── user_id            UUID NOT NULL, index
├── conversation_id    UUID NULL, FK → conversations ON DELETE CASCADE
├── role               VARCHAR(16)             "user" | "assistant"
├── content            TEXT
├── sources            JSONB                   имена источников, попавших в ответ
├── retrieved_chunks   JSONB                   пул чанков до фильтрации (для /sources)
├── model              VARCHAR(64)
├── prompt_tokens      INTEGER NULL
├── completion_tokens  INTEGER NULL
└── created_at         TIMESTAMPTZ

message_feedback
├── id          SERIAL PK
├── message_id  UUID UNIQUE, FK → chat_messages ON DELETE CASCADE
├── vote        INTEGER                       1 / -1 / NULL, CHECK
├── comment     TEXT NULL
└── created_at / updated_at TIMESTAMPTZ

files
├── id                 UUID PK
├── user_id            UUID NOT NULL, index
├── conversation_id    UUID NULL, FK → conversations ON DELETE SET NULL
├── filename           VARCHAR(255)
├── mime_type          VARCHAR(127) NULL
├── size_bytes         BIGINT
├── content            BYTEA (deferred — не тянется обычными запросами)
├── status             VARCHAR(16)             pending|processing|done|failed, CHECK
├── markdown_content   TEXT NULL               результат MinerU
├── markdown_tokens    INTEGER NULL            зарезервировано (сейчас не заполняется)
├── ocr_backend        VARCHAR(64) NULL        напр. mineru:pipeline:cyrillic
├── error_message      TEXT NULL
└── created_at / updated_at TIMESTAMPTZ

generated_documents
├── id                 UUID PK
├── user_id            UUID NOT NULL, index
├── template_file_id   UUID NULL, FK → files ON DELETE SET NULL
├── filename           VARCHAR(255)
├── format             VARCHAR(16)             docx | md
├── instructions       TEXT NULL
├── status             VARCHAR(16)             pending|processing|done|failed, CHECK
├── markdown_content   TEXT
├── size_bytes         BIGINT
├── artifact_bytes     BYTEA NULL (deferred)
├── error_message      TEXT NULL
└── created_at / updated_at TIMESTAMPTZ
```

Каскады: удаление чата удаляет его сообщения и их фидбэк; удаление
сообщения — его фидбэк; удаление файла обнуляет
`generated_documents.template_file_id`; удаление чата обнуляет
`files.conversation_id` (сами файлы остаются). `app/db/database.create_tables()`
не вызывается — только миграции.

## Как устроен поиск и контекст

1. **Индексация** (`create_collection_hybrid.py`): MinerU-JSON → юниты
   `glossary` (термины/аббревиатуры с полем `term`), `clause` (пункты норм и
   абзацы с путём раздела) и `table` (строки таблиц с шапкой). Заголовки
   попадают в `section`, оглавление и колонтитулы отбрасываются. На точку —
   два именованных вектора: `dense` (BGE-M3, 1024, cosine) и `sparse`
   (лексические веса BGE-M3).
2. **Запрос** (`app/core/retrieval.py`): точный глоссарный матч + расширение
   аббревиатур (`expand_query`), при истории — query rewriting через LLM
   (`QUERY_REWRITE`), затем гибридный поиск: dense-префетч с
   `RETRIEVAL_THRESHOLD` + sparse-префетч → слияние **RRF** на стороне
   Qdrant → до 40 кандидатов пере-скоривает cross-encoder и смешивает с RRF
   (`RERANK_ALPHA`) → дедуп по Жаккару (0.85) → топ-10.
3. **Промпт** (`app/core/context.py`): жёсткая инструкция отвечать только по
   контексту и честно писать «в положении не найдено», если ответа нет;
   блоки: чанки ЕПоЗ → приложенные документы → история → вопрос.
4. **Контекстный бюджет**: из `CONTEXT_WINDOW` вычитаются
   `RESERVE_OUTPUT_TOKENS` и `CONTEXT_SAFETY_TOKENS`; вопрос и инструкции
   неприкосновенны. Остаток делится fair-share между приложенными
   документами и чанками; история получает `HISTORY_MIN_TOKENS` (если она
   есть) и вытесняется первой. При `DOCUMENT_OVERFLOW=truncate` документ
   обрезается по границе markdown-блока, в промпт добавляется пометка о
   проценте, а в `sources` — суффикс ` (частично)`; при `strict` —
   `413`.
5. **Вложения — это «документ + ЕПоЗ»**: RAG-поиск по коллекции не
   отключается, markdown приложенного файла добавляется в контекст вместе с
   найденными чанками. Attached-документ всегда попадает в `used_sources`
   (он в промпте), но **не** в `retrieved` — там только чанки Qdrant.
6. **Токены**: при `TOKENIZER_REPO` используется точный HF-токенайзер, при
   ошибке загрузки — эвристический счётчик (кириллица/латиница считаются
   по-разному, оценка сверху).

## API — общая идея

- **`POST /v1/chat/completions`** — форма Chat Completions, полностью
  stateless: клиент присылает всю историю в `messages[]`.
- **`POST /v1/responses`** — форма Responses API: работает и stateless, и с
  `conversation_id` — тогда сервис сам собирает историю из БД
  (`HISTORY_LIMIT` последних сообщений), а клиент присылает только новый ход.
- **Платформенные расширения** (не входят в спецификации OpenAI):
  `/v1/platform/conversations`, `/v1/files`, `/v1/documents`; поля
  `conversation_id`, `status_details`, `processing_status` в объектах.
- Сообщения персистятся: в Chat Completions — всегда, в Responses — при
  `store: true` (по умолчанию; `store: false` отключает запись). Это нужно
  для фидбэка, `/sources` и повторного чтения по id.
- `feedback` и `sources` — общие для обеих форм: принимают `chatcmpl-<uuid>`,
  `resp_<uuid>` и голый UUID. Файлы — `file-<uuid>` или UUID; документы —
  `doc-<uuid>` или UUID.
- Вложения передаются в `content` сообщения списком частей:
  Chat — `{"type":"file","file":{"file_id":"file-…"}}`,
  Responses — `{"type":"input_file","file_id":"file-…"}`. Инлайновые
  `image_url`/`input_image`/`input_audio`/`file` без `file_id` отклоняются
  `400` с подсказкой использовать `/v1/files`.
- Действует «липкий» набор вложений: рабочий набор задаёт **последнее**
  сообщение с `file_id`; если `conversation_id` передан, а файлов в запросе
  нет, автоматически подхватывается последний готовый файл этого чата.

## API

Все эндпоинты требуют `X-Internal-Token` и `X-User-Id` (кроме
`PUBLIC_PATHS`), ресурсы скоупятся по `X-User-Id`; чужое — `404`.

### `POST /v1/chat/completions`

Тело:

```json
{
  "model": "epoz",
  "messages": [
    {"role": "system", "content": "Отвечай кратко"},
    {"role": "user", "content": "что такое НМЦ"},
    {"role": "assistant", "content": "НМЦ — это..."},
    {"role": "user", "content": "а какие сроки"}
  ],
  "stream": true,
  "conversation_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6"
}
```

| Поле | Тип | Обязательно | Описание |
|---|---|---|---|
| `messages` | array | да | непустой; последнее сообщение — `role: "user"`; `system`/`developer` идут в инструкции, `user`/`assistant` — в историю |
| `model` | string | нет (`epoz`) | не влияет на поведение, эхом в ответе |
| `stream` | bool | нет (`false`) | SSE `chat.completion.chunk` |
| `conversation_id` | UUID string | нет | привязать сообщения к чату; контекст генерации всё равно только из `messages[]`. Чужой/несуществующий → `404` |
| `n` | integer | нет | поддерживается только `1`; иначе `400` |
| `temperature`, `top_p` | number | нет | sampling-параметры Ollama |
| `max_tokens` / `max_completion_tokens` | integer ≥ 1 | нет | лимит ответа (`num_predict`) |
| `stream_options.include_usage` | bool | нет | добавить финальный чанк с `usage` |

Вложения — части `content` сообщения (обычно последнего; действует
«липкое» правило из общего раздела выше):

```json
{"role": "user", "content": [
  {"type": "text", "text": "Что сказано про сроки в этом документе?"},
  {"type": "file", "file": {"file_id": "file-1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2"}}
]}
```

Ограничения вложений: не больше `MAX_ATTACHED_FILES` (5) → `400`; чужой
файл → `404`; файл ещё не `done` → `400`; инлайновое вложение → `400`;
слишком большой промпт → `413`.

**Нестрим-ответ** (`chat.completion`):

```json
{
  "id": "chatcmpl-1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2",
  "object": "chat.completion",
  "created": 1735900000,
  "model": "epoz",
  "system_fingerprint": null,
  "conversation_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "РАГ — это...\n\nПроанализированные источники:\n- doc1.pdf",
      "refusal": null,
      "annotations": []
    },
    "logprobs": null,
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 412, "completion_tokens": 87, "total_tokens": 499}
}
```

**Стрим** (`stream: true`) — SSE с `chat.completion.chunk`, один `id` на все
чанки; первый чанк отдаёт `delta.role`, затем `delta.content` по токенам,
затем пустая `delta` с `finish_reason: "stop"` и `data: [DONE]`. При
`stream_options.include_usage` перед `[DONE]` приходит чанк с `usage` и
пустым `choices`. `conversation_id` — `null`, если не передан.

Блок «Проанализированные источники» добавляется в `content` в конце обычным
текстом (см. `/sources` для структурированного вида).

### `GET /v1/chat/completions/{completion_id}`

Повторно отдаёт сохранённый ответ в форме `chat.completion` (включая
`usage` из `prompt_tokens`/`completion_tokens`). Принимает `chatcmpl-<uuid>`,
`resp_<uuid>` или голый UUID. Если id указывает на сообщение пользователя
или на чужое/несуществующее — `404`.

### `DELETE /v1/chat/completions/{completion_id}`

Удаляет сохранённый ответ (и каскадно фидбэк). Ответ:
`{"id": "chatcmpl-…", "object": "chat.completion.deleted", "deleted": true}`.

### `POST /v1/responses`

Два режима:

- **без `conversation_id`** — stateless: `input` содержит всё необходимое;
- **с `conversation_id`** — `input` содержит только новый ход; история
  берётся из БД (последние `HISTORY_LIMIT` сообщений). Если вместе с
  `conversation_id` прислать историю в `input` — `400` (не молчаливый выбор
  одной из версий).

Тело:

```json
{
  "model": "epoz",
  "input": "что такое РАГ",
  "stream": true,
  "conversation_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6"
}
```

`input` также может быть непустым списком items (`{"role": ..., "content":
...}`): `input_text`/`output_text` — тексты, `input_file` — вложение. Поля
`system`/`developer` в items и `instructions` идут в инструкции.

| Поле | Тип | Описание |
|---|---|---|
| `input` | string \| array | обязателен; последний item — `role: "user"` |
| `conversation_id` | UUID string | платформенное расширение; сервер собирает историю |
| `conversation` | string \| `{"id": …}` | альтернативная запись id чата (как в OpenAI Responses) |
| `previous_response_id` | string | если `conversation`/`conversation_id` не заданы — взять чат из указанного ответа (не найден → `404`); при заданном чате игнорируется |
| `store` | bool | по умолчанию `true`; `false` — не писать сообщения в БД |
| `instructions` | string | дополнительные инструкции (у epoz фиксированный базовый промпт) |
| `metadata` | object | эхом в объекте ответа, в БД не сохраняется |
| `stream` | bool | типизированные SSE-события |
| `temperature`, `top_p` | number | sampling Ollama |
| `max_output_tokens` | integer ≥ 1 | лимит ответа |

Вложения:

```json
{"role": "user", "content": [
  {"type": "input_text", "text": "Сравни с ЕПоЗ"},
  {"type": "input_file", "file_id": "file-1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2"}
]}
```

**Нестрим-ответ** (`response`):

```json
{
  "id": "resp_1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2",
  "object": "response",
  "created_at": 1735900000,
  "status": "completed",
  "model": "epoz",
  "output": [{
    "id": "msg_1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2",
    "type": "message",
    "status": "completed",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "РАГ — это...", "annotations": [], "logprobs": []}]
  }],
  "usage": {
    "input_tokens": 412,
    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    "output_tokens": 87,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 499
  }
}
```

Объект также содержит OpenAI-совместимые поля `parallel_tool_calls`,
`tool_choice`, `tools`, `error`, `incomplete_details`, `instructions`,
`metadata`, `temperature`, `top_p`, `max_output_tokens`,
`previous_response_id`, `store`, `truncation`, `text` и платформенное
`conversation_id`.

**Стрим** — типизированные события (не единый чанк, как в Chat Completions):

```
event: response.created
data: {"type":"response.created","sequence_number":1,"response":{...}}

event: response.in_progress
event: response.output_item.added
event: response.content_part.added
event: response.output_text.delta        (на каждый токен)
event: response.output_text.done
event: response.content_part.done
event: response.output_item.done
event: response.completed                 (с usage)
```

`sequence_number` — монотонный счётчик в рамках ответа. При ошибке
приходит `event: error` с очередным номером (`seen + 1`) и `message`.

### `GET /v1/responses/{completion_id}` и `DELETE`

`GET` отдаёт `response`-объект (`status: "completed"`, `output` — `msg_…`,
`usage` из сохранённых токенов). `DELETE` удаляет сообщение и возвращает
`{"id": "resp_…", "object": "response.deleted", "deleted": true}`.
Принимаются `resp_<uuid>`, `chatcmpl-<uuid>` и UUID; чужое/несуществующее —
`404`.

### `POST/GET/DELETE /v1/chat/completions/{completion_id}/feedback`

Общий путь для обеих форм; `{completion_id}` — `chatcmpl-…`, `resp_…` или
UUID.

`POST` (все поля опциональны):

```json
{ "vote": 1, "comment": "Очень подробно" }
```

| Поле | Тип | Значения |
|---|---|---|
| `vote` | integer \| null | `1` — лайк, `-1` — дизлайк, `null` — без оценки |
| `comment` | string | опционально |

Повторный `POST` обновляет только переданные поля (непереданные не
затираются). Оценивать можно только ответы ассистента; сообщение
пользователя → `400`. Неверный `vote` → `422`.

Ответ (`POST`/`GET` при наличии оценки):

```json
{
  "message_id": "1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2",
  "vote": 1,
  "comment": "Очень подробно",
  "created_at": "2026-08-03T12:01:00",
  "updated_at": "2026-08-03T12:01:00"
}
```

`GET` без оценки возвращает `{"message_id": "…", "vote": null, "comment":
null}`. `DELETE` обнуляет `vote`/`comment` и отвечает `204`; если оценки не
было — `404`.

### `GET /v1/chat/completions/{completion_id}/sources`

```json
{
  "id": "chatcmpl-1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2",
  "retrieved": [{"text": "...", "source": "doc1.pdf", "score": 0.87}],
  "used_sources": ["doc1.pdf", "загруженный_шаблон.docx"]
}
```

`retrieved` — до 10 чанков Qdrant до фильтрации; `used_sources` — то, что
попало в ответ: имена приложенных документов (всегда, с суффиксом
` (частично)` при обрезке) и источники чанков по эвристике пересечения слов.

### Чаты — `/v1/platform/conversations`

- `POST ""` — создать чат, тело `{"title": "…"}` опционально; `201`.
- `GET ""` — список чатов пользователя, новые первыми (по `updated_at`).
- `GET "/{id}/messages"` — история сообщений с фидбэком:
  ```json
  [{"id": "9c858901-…", "role": "user", "content": "Что такое РАГ",
    "sources": [], "created_at": "2026-08-03T12:00:00", "feedback": null}]
  ```
- `PATCH "/{id}"` — переименовать, тело `{"title": "…"}`; пустой title →
  `422`.
- `DELETE "/{id}"` — удалить чат с сообщениями и фидбэком; `204`.

Если у чата не было `title`, при первом сообщении он подставляется из
первого вопроса (до 80 символов + `…`). Чат можно создать заранее или
передать новый `conversation_id` в генерации — при несуществующем id будет
`404`.

### Файлы — `/v1/files`

Полноценный OpenAI Files API с платформенными расширениями. Обработка
асинхронная: `POST` сразу возвращает объект `file`, MinerU разбирает файл в
фоне (`pending → processing → done/failed`).

#### `POST /v1/files` (`multipart/form-data`) → `201`

| Поле | Обязательно | Описание |
|---|---|---|
| `file` | да | файл, максимум 25 МиБ (`413`), MIME не ограничивается allow-list — принимается то, что умеет MinerU |
| `conversation_id` | нет | UUID чата; невалидный → `400`, чужой/несуществующий → `404` |

Ответ:

```json
{
  "id": "file-1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2",
  "object": "file",
  "bytes": 182734,
  "created_at": 1735900000,
  "filename": "шаблон.docx",
  "purpose": "assistants",
  "status": "uploaded",
  "status_details": null,
  "processing_status": "pending",
  "conversation_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6"
}
```

`status` — OpenAI-совместимый: `uploaded` (pending/processing),
`processed` (done), `error` (failed). Платформенное
`processing_status` — внутренний статус; `status_details` — текст ошибки
MinerU при `failed`.

#### `GET /v1/files` → `{"object": "list", "data": [<file>, …]}`

#### `GET /v1/files/{file_id}` → объект `file` (для polling статуса)

#### `DELETE /v1/files/{file_id}` → `{"id": "file-…", "object": "file", "deleted": true}`

Перед использованием файла в чате дождитесь `processing_status: "done"`
(иначе `400` при генерации).

### Документы — `/v1/documents`

Генерация документа по загруженному шаблону (markdown шаблона + RAG по
ЕПоЗ), тоже асинхронно.

#### `POST /v1/documents/generate` → `201`

```json
{
  "template_file_id": "file-1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2",
  "instructions": "Заполни поля договора по данным ЕПоЗ",
  "format": "docx"
}
```

| Поле | Обязательно | Описание |
|---|---|---|
| `template_file_id` | да | `file-<uuid>` или UUID; файл должен быть `done`, иначе `400`; чужой → `404` |
| `instructions` | нет | что и как заполнить |
| `format` | нет (`docx`) | `docx` (pandoc) или `md`; иначе `400` |

Ответ — объект `document`:

```json
{
  "id": "doc-1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2",
  "object": "document",
  "filename": "шаблон.docx",
  "format": "docx",
  "template_file_id": "file-…",
  "bytes": 0,
  "status": "pending",
  "status_details": null,
  "created_at": 1735900000
}
```

`status`: `pending|processing|done|failed`; при `failed` причина в
`status_details`. Ошибки генерации (включая переполнение контекста) не
роняют запрос — они попадают в статус фоновой задачи.

- `GET /v1/documents` — список, новые первыми.
- `GET /v1/documents/{document_id}` — статус/метаданные.
- `GET /v1/documents/{document_id}/download` — файл (`text/markdown` или
  DOCX MIME, `Content-Disposition: attachment`). Скачивайте после
  `status: "done"`: у незавершённого `docx` артефакта ещё нет, и ответ
  придёт с пустым телом.
- `DELETE /v1/documents/{document_id}` → `{"id": "doc-…", "object":
  "document", "deleted": true}`.

## Ошибки

Единый формат вместо FastAPI-дефолта `{"detail": ...}`:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": null, "code": null}}
```

`type` по HTTP-статусу: `400/413/415/422` → `invalid_request_error`,
`401` → `authentication_error`, `404` → `not_found_error`, остальное —
`server_error`.

Типовые случаи:

| Ситуация | Код |
|---|---|
| нет/неверный `X-Internal-Token`, нет/невалидный `X-User-Id` | `401` |
| пустой/невалидный `messages`/`input`, последнее сообщение не `user` | `400` |
| `n != 1`, неверные `temperature`/`top_p`/`max_tokens` | `400` |
| `conversation_id` вместе с историей в `input` (Responses) | `400` |
| инлайновое вложение вместо `file_id` | `400` |
| файл не `done`, файлов больше `MAX_ATTACHED_FILES`, шаблон не готов | `400` |
| невалидный `format` у документа | `400` |
| промпт не влезает в контекст (`DOCUMENT_OVERFLOW=strict` или вопрос+инструкции) | `413` |
| файл больше 25 МиБ | `413` |
| чужой/несуществующий чат, сообщение, файл, документ | `404` |
| невалидный `completion_id`/`file_id`/`document_id` (`parse_*`), неверный `vote`, пустой `title` при `PATCH` | `422` |

Валидационные ошибки Pydantic и невалидные UUID в path-параметрах
перехватываются и отдаются как `400` (`_VALIDATION_STATUS`), поэтому `422`
в ответах встречается только там, где он поднят явно (`parse_*`, `vote`,
`title`).

## Примеры curl

```bash
BASE=http://127.0.0.1:8001
TOKEN='<MASTER_INTERNAL_TOKEN из .env>'
U=11111111-1111-1111-1111-111111111111
AUTH=(-H "X-Internal-Token: $TOKEN" -H "X-User-Id: $U")

# health — публичный, без токена
curl -s "$BASE/health"

# Chat Completions без привязки к чату (с request_id для поиска в Loki)
curl -s -X POST "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" "${AUTH[@]}" \
  -H "X-Request-Id: demo-chat-1" \
  -d '{"model":"epoz","messages":[{"role":"user","content":"что такое НМЦ"}]}'

# Chat Completions стримом
curl -sN -X POST "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" "${AUTH[@]}" \
  -d '{"model":"epoz","stream":true,"messages":[{"role":"user","content":"что такое РАГ"}]}'

# Responses с conversation_id: input — только новый ход
CID=$(curl -s -X POST "$BASE/v1/platform/conversations" \
  -H "Content-Type: application/json" "${AUTH[@]}" \
  -d '{"title":"Тестовый чат"}' | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')

curl -sN -X POST "$BASE/v1/responses" \
  -H "Content-Type: application/json" "${AUTH[@]}" \
  -d "{\"model\":\"epoz\",\"conversation_id\":\"$CID\",\"stream\":true,\"input\":\"что такое РАГ\"}"

# Загрузить шаблон, дождаться обработки
FILE=$(curl -s -X POST "$BASE/v1/files" "${AUTH[@]}" \
  -F "file=@./шаблон.docx" -F "conversation_id=$CID" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')

curl -s "$BASE/v1/files/$FILE" "${AUTH[@]}"        # polling до processing_status=done

# Спросить по приложенному документу (Chat Completions)
curl -s -X POST "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" "${AUTH[@]}" \
  -d "{\"model\":\"epoz\",\"messages\":[{\"role\":\"user\",\"content\":[
        {\"type\":\"text\",\"text\":\"Что сказано про сроки?\"},
        {\"type\":\"file\",\"file\":{\"file_id\":\"$FILE\"}}]}]}"

# Сгенерировать документ по шаблону и скачать
DOC=$(curl -s -X POST "$BASE/v1/documents/generate" \
  -H "Content-Type: application/json" "${AUTH[@]}" \
  -d "{\"template_file_id\":\"$FILE\",\"instructions\":\"Заполни поля договора\",\"format\":\"docx\"}" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')

curl -s "$BASE/v1/documents/$DOC" "${AUTH[@]}"     # polling до status=done
curl -s -OJ "$BASE/v1/documents/$DOC/download" "${AUTH[@]}"

# Источники и фидбэк (ID — тот же, что в ответе)
RESP=resp_1e6b7ee7-d5bb-4f0a-8f9e-a06f19a8f3c2
curl -s "$BASE/v1/chat/completions/$RESP/sources" "${AUTH[@]}"
curl -s -X POST "$BASE/v1/chat/completions/$RESP/feedback" \
  -H "Content-Type: application/json" "${AUTH[@]}" \
  -d '{"vote":1,"comment":"Хороший ответ"}'

# Ошибки: без внутреннего токена -> 401
curl -s -X POST "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" -H "X-User-Id: $U" \
  -d '{"messages":[{"role":"user","content":"привет"}]}'
```

## Тесты

```bash
pytest tests/ -q
```

Тесты не требуют БД, Ollama и GPU: поднимается только ASGI-приложение с
моками/пустыми зависимостями. Нужен `.env` (загружается `Settings`); при
`ENV=prod` — валидный `MASTER_INTERNAL_TOKEN`.

| Файл | Что проверяет |
|---|---|
| `tests/test_internal_auth.py` | матрицу auth: без/неверный токен, валидный токен + `X-User-Id`, публичный `/health`, echo `X-Request-Id`, режим `off`, отсутствие docs в prod, fail-closed конфигурацию |
| `tests/test_no_eager_embedder.py` | импорт приложения не грузит модели; пустой `EMBED_DEVICE` → `cpu` |
| `tests/test_logging.py` | JSON Lines-контракт, редактирование секретов, access-лог на `401`, нормализацию path, `setup_logging` |

`tests/chunks_by_doc.py`, `tests/search_keywords.py`,
`tests/search_vector.py` — не pytest-тесты, а dev-утилиты для просмотра
индекса (нужны Qdrant и модель в кэше):

```bash
python tests/chunks_by_doc.py --source "ЕПоЗ_декабрь 2025" --type clause
python tests/search_vector.py "порядок создания закупочной комиссии" --top 10
python tests/search_keywords.py "состав комиссии" --explain
```

## Оценка качества

```bash
python eval/evaluate.py --top 10          # recall@k, hit@k, mrr, nDCG@k
python eval/evaluate.py --debug           # показать чанки для recall < 1
```

Эталоны — `eval/golden.json` (вопрос → документы/разделы). Нужны поднятый
Qdrant с проиндексированной коллекцией и BGE-M3 в кэше.

`eval/grounding_check.py` — **устаревший** скрипт: он написан под старую
сигнатуру `stream_answer(question, history)` и с текущим
`app/core/llm.py` не запускается. Для проверки качества используйте
`evaluate.py` и обычные запросы к `/v1/chat/completions`.

## Структура репозитория

```
main.py                        FastAPI-приложение, middleware, запуск uvicorn
logging_setup.py               JSON-форматтер и setup_logging
log_context.py                 request-scoped ContextVar (request_id/user_id/agent_id)
app/
├── api/
│   ├── chat.py                POST/GET/DELETE /v1/chat/completions
│   ├── responses.py           POST/GET/DELETE /v1/responses + SSE
│   ├── feedback.py            фидбэк к ответу
│   ├── sources.py             источники ответа
│   ├── conversations.py       /v1/platform/conversations
│   ├── files.py               /v1/files + фоновая обработка MinerU
│   ├── documents.py           /v1/documents + генерация по шаблону
│   ├── generation.py          общий слой: resolve_files, generate, persist
│   ├── openai_request.py      парсинг content-частей и file_id
│   ├── openai_format.py       объект file
│   ├── content.py             legacy-хелпер extract_text (сейчас не используется)
│   └── deps.py                разбор id и проверка владения
├── core/
│   ├── config.py              Settings (.env)
│   ├── auth.py                get_user_id из request.state
│   ├── platform_security.py   X-Internal-Token, X-User-Id, access-лог
│   ├── retrieval.py           гибридный поиск, rerank, глоссарий
│   ├── embedder.py            BGE-M3 dense/sparse + cross-encoder
│   ├── glossary.py            термины/аббревиатуры из Qdrant
│   ├── context.py             контекстный бюджет и промпты
│   ├── llm.py                 Ollama, query rewrite, генерация
│   ├── mineru.py              клиент MinerU
│   └── tokens.py              точный/эвристический счётчик токенов
├── db/{database,crud}.py
└── models/models.py
migrations/                    Alembic
create_collection_hybrid.py    офлайн-индексация ЕПоЗ в Qdrant
eval/                          оценка retrieval/grounding
tests/                         pytest + dev-утилиты
mineru/Dockerfile              локальная CPU-сборка MinerU
docker-compose.yaml            db + qdrant + mineru
```

## Известные ограничения

- **Фоновые задачи живут в процессе.** Очереди/ретраев нет: задачи
  `pending` перезапускаются reaper'ом при старте, но при падении процесса
  посреди работы возможен повторный вызов MinerU/LLM. Держите один
  worker: несколько процессов поднимут несколько reaper'ов и могут взять
  одну задачу дважды.
- **Нет allow-list MIME при загрузке** — принимается любой файл до 25 МиБ;
  пригодность определяет MinerU (ошибка → `status: "failed"`).
- `files.markdown_tokens` и `set_file_tokens` — зарезервированы, но
  обработка файла их не заполняет: токены считаются при сборке промпта.
- Приложенный документ попадает в `used_sources` всегда (он в промпте), даже
  если ответ фактически не опирался на него; при обрезке — с суффиксом
  ` (частично)`.
- Проверка доступности MinerU при старте не выполняется (`is_available`
  есть, но не вызывается): недоступность видна как `failed` у файла.
- `eval/grounding_check.py` устарел (см. «Оценка качества»).
- TLS приложение не терминирует; сервис слушает loopback и не должен быть
  доступен в обход мастера.
