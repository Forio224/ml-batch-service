import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ml_batch_service.api.routes import router
from ml_batch_service.config import Settings
from ml_batch_service.domain.protocols import JobRepository, MLModel
from ml_batch_service.infrastructure.ml.iris_model import IrisClassifier
from ml_batch_service.infrastructure.storage.sqlite_repo import SqliteJobRepository
from ml_batch_service.services.job_service import JobService

logger = logging.getLogger(__name__)


def configure_logging(level_name: str) -> None:
    """Configure root logging to stdout with a structured timestamp format.

    Args:
        level_name: Logging level name such as INFO or DEBUG.
    """
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stdout,
        force=True,
    )


def create_app(
    settings: Settings | None = None,
    repository: JobRepository | None = None,
    model: MLModel | None = None,
) -> FastAPI:
    """Build and wire the FastAPI application with lifespan management.

    Args:
        settings: Optional runtime settings override.
        repository: Optional pre-configured JobRepository (useful in tests).
        model: Optional MLModel override (useful in tests).

    Returns:
        Configured FastAPI application instance.
    """
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging(cfg.log_level)
        owned_repo: SqliteJobRepository | None = None
        active_repo: JobRepository
        if repository is None:
            cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
            owned_repo = SqliteJobRepository(cfg.db_path)
            await owned_repo.connect()
            active_repo = owned_repo
        else:
            active_repo = repository

        active_model: MLModel = model if model is not None else IrisClassifier()
        service = JobService(
            repository=active_repo,
            model=active_model,
            worker_count=cfg.worker_count,
            max_batch_size=cfg.max_batch_size,
        )
        application.state.job_service = service
        await service.start()
        logger.info("ml-batch-service started")
        try:
            yield
        finally:
            await service.stop()
            if owned_repo is not None:
                await owned_repo.close()
            logger.info("ml-batch-service stopped")

    application = FastAPI(
        title="ML Batch Prediction Service",
        version="0.1.0",
        description="Asynchronous batch ML predictions on Iris with job tracking.",
        lifespan=lifespan,
    )
    application.include_router(router)
    return application


app = create_app()
