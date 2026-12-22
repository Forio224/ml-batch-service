import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from ml_batch_service.domain.models import IrisFeatures, Job, JobStatus, JobSummary


class FakeJobRepository:
    """In-memory JobRepository fake for isolated service unit tests."""

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}

    async def create(self, job: Job) -> None:
        self.jobs[job.id] = job

    async def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    async def list_all(self) -> list[JobSummary]:
        ordered = sorted(
            self.jobs.values(),
            key=lambda j: j.created_at,
            reverse=True,
        )
        return [
            JobSummary(
                id=j.id,
                status=j.status,
                created_at=j.created_at,
                updated_at=j.updated_at,
                error=j.error,
            )
            for j in ordered
        ]

    async def update_status(
        self,
        job_id: str,
        status: JobStatus,
        result: list[str] | None = None,
        error: str | None = None,
    ) -> None:
        job = self.jobs[job_id]
        job.status = status
        if result is not None:
            job.result = result
        if error is not None:
            job.error = error
        job.updated_at = datetime.now(UTC)

    async def fail_interrupted(self, reason: str) -> int:
        count = 0
        for job in self.jobs.values():
            if job.status in (JobStatus.PENDING, JobStatus.RUNNING):
                job.status = JobStatus.FAILED
                job.error = reason
                job.updated_at = datetime.now(UTC)
                count += 1
        return count


class FakeMLModel:
    """Deterministic MLModel fake returning a constant label per item."""

    def __init__(self, label: str = "setosa") -> None:
        self.label = label
        self.calls: int = 0

    def predict(self, items: list[IrisFeatures]) -> list[str]:
        self.calls += 1
        return [self.label for _ in items]


class FailingMLModel:
    """MLModel fake that always raises an error during inference."""

    def __init__(self, message: str = "model boom") -> None:
        self.message = message

    def predict(self, items: list[IrisFeatures]) -> list[str]:
        raise RuntimeError(self.message)


class SlowMLModel:
    """Blocking MLModel fake tracking peak concurrency across worker threads."""

    def __init__(self, delay_seconds: float = 0.15) -> None:
        self.delay_seconds = delay_seconds
        self._lock = threading.Lock()
        self.active = 0
        self.max_concurrent = 0

    def predict(self, items: list[IrisFeatures]) -> list[str]:
        with self._lock:
            self.active += 1
            self.max_concurrent = max(self.max_concurrent, self.active)
        try:
            time.sleep(self.delay_seconds)
            return ["setosa" for _ in items]
        finally:
            with self._lock:
                self.active -= 1


@pytest.fixture
def iris_item_factory() -> Callable[..., IrisFeatures]:
    def _factory(
        sepal_length: float = 5.1,
        sepal_width: float = 3.5,
        petal_length: float = 1.4,
        petal_width: float = 0.2,
    ) -> IrisFeatures:
        return IrisFeatures(
            sepal_length=sepal_length,
            sepal_width=sepal_width,
            petal_length=petal_length,
            petal_width=petal_width,
        )

    return _factory


@pytest.fixture
def iris_payload_factory() -> Callable[[int], dict[str, list[dict[str, float]]]]:
    def _factory(count: int) -> dict[str, list[dict[str, float]]]:
        return {
            "items": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                }
                for _ in range(count)
            ]
        }

    return _factory
