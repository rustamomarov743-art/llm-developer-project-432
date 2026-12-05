# ИИ-генератор карточки товара


[![hexlet-check](https://github.com/rustamomarov743-art/llm-developer-project-432/actions/workflows/hexlet-check.yml/badge.svg)](https://github.com/rustamomarov743-art/llm-developer-project-432/actions)

Соберите бэкенд-сервис, который принимает документы поставщиков в форматах pdf, docx и
xlsx, строит по ним поисковый индекс и генерирует черновик карточки товара — с
указанием источников, списком недостающих данных и уровнем уверенности. По пути
освоите LLM-клиент с ретраями, строгий контракт результата на Pydantic, разбор
офисных документов и чанкинг, локальные эмбеддинги с pgvector и гибридный поиск,
цитирование с проверкой источников, учёт стоимости вызовов, метрики генерации и
защиту от инъекций через документы и утечек персональных данных.

Учебный проект Хекслета: https://ru.hexlet.io/programs/llm-developer


## Стек

- Python

## Установка

Требуются `mise` и доступный локальный или удалённый Docker Engine с Compose plugin. Установку и подключение Docker разработчик выполняет самостоятельно; командам проекта достаточно доступного Docker CLI.

```bash
git clone https://github.com/rustamomarov743-art/llm-developer-project-432.git
cd llm-developer-project-432
mise trust
mise install
mise run install
cp .env.example .env
```

`mise` устанавливает Python 3.12 и `uv`; зависимости приложения фиксируются в `uv.lock`.

## Использование

Поднимите PostgreSQL с pgvector, Temporal и его веб-интерфейс:

```bash
mise run infra
mise run ps
```

Temporal UI доступен на http://localhost:8233. Данные PostgreSQL сохраняются в именованном volume.

Примените миграции, запустите API и в отдельном терминале — worker Temporal:

```bash
mise run migrate
mise run api
mise run worker
```

Для обращения к модели запустите локальный сервер LM Studio на порту `1234` и укажите загруженную модель в `LLM_MODEL`. Для проверки использовалась небольшая Qwen2.5 0.5B Instruct; следующие команды загружают её под идентификатором `local-model` из `.env.example`:

```bash
lms get https://huggingface.co/lmstudio-community/Qwen2.5-0.5B-Instruct-GGUF --gguf -y
lms server start -p 1234
lms load qwen2.5-0.5b-instruct --identifier local-model -y
```

Адрес и другие параметры клиента настраиваются в `.env`; автоматические тесты не обращаются ни к LLM, ни к модели эмбеддингов.

Синхронная генерация по сырому тексту выполняется через `POST /generate`. Основной асинхронный режим принимает документы через `POST /jobs` с обязательным заголовком `Idempotency-Key`:

```bash
curl -X POST http://localhost:8000/jobs \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: kettle-1' \
  -d '{"document_ids":["UUID_ДОКУМЕНТА"],"hint":"Чайник KTL-1700"}'
```

Состояние и черновик со списком источников доступны по `GET /jobs/{job_id}`. Задача последовательно проходит `parsing`, `indexing`, `searching`, `extracting`, `generating`, `reviewing` и `awaiting_confirmation`. Черновик подтверждается или отклоняется через `POST /workflows/{job_id}/confirm` и `POST /workflows/{job_id}/reject`. Прежний режим `POST /jobs` с полем `text` сохранён для совместимости.

В документном режиме модель видит и возвращает только короткие `source_id` (`S1`, `S2`, …); она не создаёт UUID. Приложение само переводит псевдонимы в `fragment_id` в результате карточки и проверяет, что фрагмент существует и входил в показанный модели контекст; нарушение вызывает переделку. Проверяющая модель получает тексты заявленных источников с теми же псевдонимами и сверяет с ними утверждения. Контекст содержит только гибридно найденные фрагменты выбранных документов, удаляет повторы и ограничен `GENERATION_CONTEXT_MAX_CHARS` символами; число результатов до сборки ограничивает `GENERATION_SEARCH_LIMIT`.

Документы загружаются через `POST /documents` с полем `file` в `multipart/form-data`. Поддерживаются PDF, DOCX и XLSX размером до 10 МиБ; повтор файла с тем же содержимым возвращает исходный документ. Файлы сохраняются в `data/uploads/`, состояние и счётчик фрагментов доступны по `GET /documents/{document_id}`. Обработка выполняется тем же `mise run worker`: после разбора отдельная activity вычисляет эмбеддинги, затем документ получает состояние `indexed` либо `failed` с причиной. PDF без текстового слоя не проходит OCR и завершается отказом. Размер и перекрытие фрагментов настраиваются через `DOCUMENT_CHUNK_SIZE` и `DOCUMENT_CHUNK_OVERLAP`.

Локальные эмбеддинги вычисляет `google/embeddinggemma-300m` через `sentence-transformers`. Модель скачивается один раз в кеш Hugging Face. Доступ к ней нужно один раз разрешить на [странице модели](https://huggingface.co/google/embeddinggemma-300m) и выполнить `uv run hf auth login` с read-token. `EMBEDDING_DEVICE=auto` выбирает CUDA при её доступности в PyTorch, иначе CPU; для CUDA нужен соответствующий вариант PyTorch. Размер пачки задаёт `EMBEDDING_BATCH_SIZE`.

Команда досчёта обрабатывает отсутствующие и устаревшие векторы и при повторном запуске ничего не пересчитывает:

```bash
mise run index-documents
```

Поиск доступен через `GET /search` в режимах `vector`, `fulltext` и `hybrid`:

```bash
curl --get http://localhost:8000/search \
  --data-urlencode "q=мотор 800 Вт" \
  --data-urlencode "mode=hybrid" \
  --data-urlencode "limit=10"
```

Поддерживаются фильтры `document_id`, `article`, `brand`, `page`, `section` и переопределение порога через `min_score`. Настроенные пороги находятся в `.env`; измерения и обоснование записаны в [ADR-0002](docs/adr/0002-local-hybrid-search.md).

## Стоимость, трассировка и метрики

Каждый успешный ответ модели сохраняется в `llm_calls` с идентификаторами задачи и запроса, моделью, входными и выходными токенами, стоимостью и длительностью. Цены задаются десятичными значениями за один миллион токенов в `LLM_INPUT_PRICE_PER_MILLION`, `LLM_OUTPUT_PRICE_PER_MILLION` и аналогичных настройках `LLM_UTILITY_*`; расчёт использует `Decimal`. Основная модель извлекает факты, генерирует и исправляет карточку. Проверка карточки и оценка groundedness используют `LLM_UTILITY_MODEL`. Отсутствие `usage` или ошибка учёта не скрываются.

Разбивка расходов по моделям и стоимость одной задачи:

```bash
docker compose exec postgres psql -U card -d card -c \
  "SELECT model, COUNT(*) AS calls, SUM(cost) AS total_cost FROM llm_calls GROUP BY model ORDER BY model;"
docker compose exec postgres psql -U card -d card -c \
  "SELECT SUM(cost) AS total_cost FROM llm_calls WHERE job_id = 'UUID_ЗАДАЧИ';"
```

API принимает `X-Request-ID` либо создаёт UUID и возвращает его в одноимённом заголовке. Идентификатор передаётся в Temporal; `job_id` связывает логи handler, activity и вызовов модели. Для поиска цепочки выберите `job_id` из ответа `POST /jobs` и найдите его в выводе API и worker.

При запущенных PostgreSQL, Temporal, worker и LM Studio эталонный прогон выполняется командой:

```bash
make eval
make eval FULL=1  # все пять документов
```

Без `FULL=1` используются документы из `eval_defaults` в `data/golden_cards.json`. Каждая карточка получает точность характеристик, корректность цитирования и оценку groundedness моделью-судьёй. Последняя метрика является оценкой модели, а не доказательством истинности. Скан без текстового слоя в полном прогоне отмечается как ожидаемый отказ и не входит в средние. После оценки runner автоматически отклоняет черновик, завершая workflow. Таблица печатается в терминал, а полный JSON с конфигурацией, карточками, деталями метрик, идентификаторами и стоимостью сохраняется в `evals/reports/`. В поле `weakest_metric` отчёт называет самую слабую метрику прогона и объясняет наблюдаемый результат.

Первый запуск миграций выводит `Applied 001_enable_vector.sql`, повторный — `No new migrations`. Проверки состояния:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/health/ready
```

`GET /health` не обращается к БД. `GET /health/ready` проверяет соединение и активность расширения `vector`, при недоступной базе возвращает 503.

Проверка кода:

```bash
mise run test
mise run lint
```

Тесты БД автоматически пропускаются, если PostgreSQL не запущен. Для остановки инфраструктуры используйте `mise run down`; volume с данными сохраняется.

Исходные документы поставщиков без переименования и пересохранения находятся в `data/`.

---

<details>
<summary>Автоматические тесты Хекслета</summary>

Тесты запускаются на каждый коммит. За запуск отвечает файл `.github/workflows/hexlet-check.yml` — не удаляйте и не переименовывайте ни его, ни репозиторий.

</details>

## О Хекслете

[Хекслет](https://ru.hexlet.io/) — школа программирования: авторские программы обучения с практикой, поддержкой наставников и реальными проектами, которые остаются в резюме. Этот репозиторий — один из таких проектов.
