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

Адрес и другие параметры клиента настраиваются в `.env`; автоматические тесты не обращаются к модели.

Синхронная генерация выполняется через `POST /generate`. Асинхронная — через `POST /jobs` с обязательным заголовком `Idempotency-Key`; состояние доступно по `GET /jobs/{job_id}`. Черновик подтверждается или отклоняется через `POST /workflows/{job_id}/confirm` и `POST /workflows/{job_id}/reject`.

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
