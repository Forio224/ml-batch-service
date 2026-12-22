# ml-batch-service

Веб-сервис на FastAPI и Python 3.12+ для асинхронной пакетной обработки ML-предсказаний (классификатор Iris) с отслеживанием статуса задач в SQLite.

## Документация

- [Техническое задание](docs/TASK.md)
- [Архитектура и проектные решения](docs/DESIGN.md)
- [Краткий отчёт и выводы](docs/REPORT.md)

## Архитектура

```
src/ml_batch_service/
├── config.py        # настройки приложения (pydantic-settings)
├── domain/          # модели (Job, IrisFeatures, JobStatus), исключения, Protocol-контракты
├── services/        # JobService: очередь asyncio.Queue, пул воркеров, asyncio.to_thread
├── infrastructure/  # SqliteJobRepository (aiosqlite) и IrisClassifier (scikit-learn)
└── api/             # FastAPI-роуты, Pydantic-схемы, lifespan
```

## Быстрый запуск локально

Требуется Python 3.12+ и [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run uvicorn ml_batch_service.api.main:app --reload
```

Swagger UI откроется по адресу `http://127.0.0.1:8000/docs`.

### Переменные окружения

| Переменная | По умолчанию | Описание |
| --- | --- | --- |
| `DB_PATH` | `jobs.db` | Путь к файлу базы SQLite |
| `WORKER_COUNT` | `2` | Число параллельных воркеров |
| `MAX_BATCH_SIZE` | `1000` | Максимальный размер батча |
| `LOG_LEVEL` | `INFO` | Уровень логирования (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

## Запуск в Docker

```bash
docker build -t ml-batch-service .
docker run --rm -p 8000:8000 -v ml_batch_data:/app/data ml-batch-service
```

## Примеры запросов

Проверка состояния сервиса:

```bash
curl http://127.0.0.1:8000/health
```

Отправка батча на предсказание (`202 Accepted`):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
      {"sepal_length": 6.9, "sepal_width": 3.1, "petal_length": 5.4, "petal_width": 2.1}
    ]
  }'
```

Проверка статуса задачи:

```bash
curl http://127.0.0.1:8000/api/v1/jobs/<job_id>
```

Получение результата предсказаний (`200 OK`, либо `409 Conflict`, если задача не завершена):

```bash
curl http://127.0.0.1:8000/api/v1/jobs/<job_id>/result
```

Список всех задач:

```bash
curl http://127.0.0.1:8000/api/v1/jobs
```

## Проверки качества и тесты

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest
```
