import asyncio
import logging
import time
from datetime import UTC, datetime
from uuid import uuid4

from ml_batch_service.domain.exceptions import JobNotFoundError, JobNotReadyError
from ml_batch_service.domain.models import IrisFeatures, Job, JobStatus, JobSummary
from ml_batch_service.domain.protocols import JobRepository, MLModel

logger = logging.getLogger(__name__)

INTERRUPTED_REASON = "Interrupted by service restart"


class JobService:
    """Application service managing async batch prediction jobs and workers."""

    def __init__(
        self,
        repository: JobRepository,
        model: MLModel,
        worker_count: int = 2,
        max_batch_size: int = 1000,
    ) -> None:
        """Initialize the job service with persistence, model, and pool settings.

        Args:
            repository: Persistence adapter for job records.
            model: Synchronous ML model invoked in a worker thread.
            worker_count: Number of concurrent background worker tasks.
            max_batch_size: Maximum allowed number of items per batch.
        """
        if worker_count < 1:
            raise ValueError("worker_count must be >= 1")
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")

        self._repository = repository
        self._model = model
        self._worker_count = worker_count
        self._max_batch_size = max_batch_size
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []
        self._started = False

    async def start(self) -> None:
        """Fail leftover jobs from previous runs and start the worker pool."""
        if self._started:
            return

        interrupted = await self._repository.fail_interrupted(INTERRUPTED_REASON)
        logger.info(
            "Starting JobService with %d workers (interrupted jobs failed: %d)",
            self._worker_count,
            interrupted,
        )
        self._workers = [
            asyncio.create_task(
                self._worker_loop(worker_id),
                name=f"ml-worker-{worker_id}",
            )
            for worker_id in range(1, self._worker_count + 1)
        ]
        self._started = True

    async def stop(self) -> None:
        """Gracefully stop all background workers."""
        if not self._started:
            return

        logger.info("Stopping JobService worker pool (%d workers)", len(self._workers))
        for _ in self._workers:
            await self._queue.put(None)

        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._started = False
        logger.info("JobService worker pool stopped")

    async def submit_job(self, items: list[IrisFeatures]) -> Job:
        """Validate batch size, persist a pending job, and enqueue it.

        Args:
            items: List of Iris feature vectors to classify.

        Returns:
            Newly created Job in PENDING status.

        Raises:
            ValueError: If batch size is outside [1, max_batch_size].
        """
        if not 1 <= len(items) <= self._max_batch_size:
            raise ValueError(
                f"Batch size must be between 1 and {self._max_batch_size}, "
                f"got {len(items)}"
            )

        now = datetime.now(UTC)
        job = Job(
            id=str(uuid4()),
            status=JobStatus.PENDING,
            items=items,
            created_at=now,
            updated_at=now,
        )
        await self._repository.create(job)
        await self._queue.put(job.id)
        logger.info("Job %s created (batch_size=%d)", job.id, len(items))
        return job

    async def get_job(self, job_id: str) -> Job:
        """Return a job by identifier or raise JobNotFoundError.

        Args:
            job_id: Unique job identifier.

        Returns:
            Matching Job entity.

        Raises:
            JobNotFoundError: If no job exists with the given id.
        """
        job = await self._repository.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job

    async def get_job_result(self, job_id: str) -> list[str]:
        """Return predictions for a completed job.

        Args:
            job_id: Unique job identifier.

        Returns:
            List of predicted class labels in input order.

        Raises:
            JobNotFoundError: If the job does not exist.
            JobNotReadyError: If the job is not in COMPLETED status.
        """
        job = await self.get_job(job_id)
        if job.status is not JobStatus.COMPLETED or job.result is None:
            raise JobNotReadyError(job_id, job.status)
        return job.result

    async def list_jobs(self) -> list[JobSummary]:
        """List metadata for all persisted jobs.

        Returns:
            List of JobSummary records ordered by creation time descending.
        """
        return await self._repository.list_all()

    async def _worker_loop(self, worker_id: int) -> None:
        """Consume job IDs from the queue until a shutdown sentinel is received.

        Args:
            worker_id: Sequential worker number used in log messages.
        """
        logger.debug("Worker %d started", worker_id)
        while True:
            job_id = await self._queue.get()
            try:
                if job_id is None:
                    logger.debug("Worker %d received shutdown signal", worker_id)
                    return
                await self._process_job(job_id, worker_id)
            finally:
                self._queue.task_done()

    async def _process_job(self, job_id: str, worker_id: int) -> None:
        """Execute ML inference for a single job off the event loop.

        Args:
            job_id: Identifier of the job to process.
            worker_id: Sequential worker number used in log messages.
        """
        job = await self._repository.get(job_id)
        if job is None:
            logger.warning("Worker %d skipped missing job %s", worker_id, job_id)
            return

        await self._repository.update_status(job_id, JobStatus.RUNNING)
        logger.info(
            "Worker %d started job %s (batch_size=%d)",
            worker_id,
            job_id,
            len(job.items),
        )
        started = time.perf_counter()
        try:
            predictions = await asyncio.to_thread(self._model.predict, job.items)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.exception(
                "Worker %d failed job %s after %.2f ms",
                worker_id,
                job_id,
                elapsed_ms,
            )
            await self._repository.update_status(
                job_id,
                JobStatus.FAILED,
                error=str(exc),
            )
            return

        elapsed_ms = (time.perf_counter() - started) * 1000
        await self._repository.update_status(
            job_id,
            JobStatus.COMPLETED,
            result=predictions,
        )
        logger.info(
            "Worker %d completed job %s in %.2f ms",
            worker_id,
            job_id,
            elapsed_ms,
        )
