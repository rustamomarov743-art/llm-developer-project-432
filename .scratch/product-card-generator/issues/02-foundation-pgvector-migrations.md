# Каркас, pgvector и миграции

Type: task
Labels: wayfinder:task
Status: resolved
Blocked by: 01

## Question

Как подготовить стартовый каркас FastAPI, PostgreSQL с pgvector, Temporal, идемпотентные миграции, пул соединений и обязательный набор документов так, чтобы выполнялись все критерии второго шага?

Источник и критерии готовности: `D:/projects/hexlet/llm-developer-project-432-steps/step2.md`.

## Answer

Совместно выбран и реализован минимальный каркас второго шага, без переноса Celery, RabbitMQ и незавершённых обработчиков из шаблона:

- `mise` управляет Python 3.12 и `uv`; зависимости зафиксированы в `uv.lock`, добавлены команды установки, тестов, линтера, миграций, API и Compose.
- `docker-compose.yml` содержит PostgreSQL с образом `pgvector/pgvector:pg16`, Temporal `auto-setup` и Temporal UI. У Temporal собственный health-check по адресу контейнера; UI доступен на порту 8233. Проект не привязан к WSL: задачи вызывают обычный Docker CLI, локальный или удалённый engine выбирает разработчик.
- Первая SQL-миграция активирует `vector` и создаёт `schema_migrations`. Раннер применяет файлы по порядку в транзакциях под advisory lock PostgreSQL и не повторяет применённые версии. Выбор записан в `docs/adr/0001-sql-migrations.md`.
- Пул `psycopg_pool.ConnectionPool` создаётся в lifespan FastAPI без ожидания БД и закрывается при остановке. `pool()` возвращает пул, `connection()` выдаёт соединение контекстным менеджером на операцию.
- `GET /health` не зависит от БД. `GET /health/ready` проверяет соединение и наличие расширения, при недоступности возвращает 503; после восстановления БД готовность восстанавливается без перезапуска API.
- В `data/` перенесены шесть обязательных файлов из корня источника без изменений; массовый корпус `supplier-docs/` не включён. Документы закоммичены в `fcbe983`.
- README описывает установку, запуск, миграции, проверки и остановку инфраструктуры.

Проверено на реальной инфраструктуре:

- `mise run test`: 5 passed; `mise run lint`: Ruff и проверка форматирования зелёные.
- Первый запуск миграций: `Applied 001_enable_vector.sql`; второй: `No new migrations`.
- PostgreSQL и Temporal в Compose имеют статус healthy, Temporal UI возвращает HTTP 200.
- При работающей БД readiness возвращает 200 с `vector: true`; после остановки БД liveness возвращает 200, readiness — 503; после запуска БД readiness снова 200.
