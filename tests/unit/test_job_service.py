import asyncio
from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from tests.conftest import (
    FailingMLModel,
    FakeJobRepository,
    FakeMLModel,
    SlowMLModel,
)

from ml_batch_service.domain.exceptions import JobNotFoundError, JobNotReadyError
from ml_batch_service.domain.models import IrisFeatures, Job, JobStatus
from ml_batch_service.services.job_service import INTERRUPTED_REASON, JobService


async def _wait_for_terminal(service: JobService, job_id: str) -> Job:
    for _ in range(100):
        job = await service.get_job(job_id)
        if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not reach terminal status in time")


async def test_submit_and_complete_job(
    iris_item_factory: Callable[..., IrisFeatures],
) -> None:
    repo = FakeJobRepository()
    model = FakeMLModel(label="versicolor")
    service = JobService(repository=repo, model=model, worker_count=1)
    await service.start()
    try:
        created = await service.submit_job([iris_item_factory(), iris_item_factory()])
        assert created.status is JobStatus.PENDING

        finished = await _wait_for_terminal(service, created.id)
        assert finished.status is JobStatus.COMPLETED
        assert await service.get_job_result(created.id) == ["versicolor", "versicolor"]
        assert model.calls == 1
    finally:
        await service.stop()


async def test_failed_model_sets_failed_status_and_error(
    iris_item_factory: Callable[..., IrisFeatures],
) -> None:
    repo = FakeJobRepository()
    service = JobService(
        repository=repo,
        model=FailingMLModel("inference crashed"),
        worker_count=1,
    )
    await service.start()
    try:
        created = await service.submit_job([iris_item_factory()])
        finished = await _wait_for_terminal(service, created.id)

        assert finished.status is JobStatus.FAILED
        assert finished.error == "inference crashed"
        with pytest.raises(JobNotReadyError):
            await service.get_job_result(created.id)
    finally:
        await service.stop()


async def test_start_marks_interrupted_jobs_as_failed(
    iris_item_factory: Callable[..., IrisFeatures],
) -> None:
    repo = FakeJobRepository()
    now = datetime.now(UTC)
    await repo.create(
        Job(
            id="old-running",
            status=JobStatus.RUNNING,
            items=[iris_item_factory()],
            created_at=now,
            updated_at=now,
        )
    )
    service = JobService(repository=repo, model=FakeMLModel(), worker_count=1)
    await service.start()
    try:
        job = await service.get_job("old-running")
        assert job.status is JobStatus.FAILED
        assert job.error == INTERRUPTED_REASON
    finally:
        await service.stop()


async def test_worker_pool_respects_concurrency_limit(
    iris_item_factory: Callable[..., IrisFeatures],
) -> None:
    repo = FakeJobRepository()
    model = SlowMLModel(delay_seconds=0.08)
    service = JobService(repository=repo, model=model, worker_count=2)
    await service.start()
    try:
        jobs = [await service.submit_job([iris_item_factory()]) for _ in range(4)]
        for job in jobs:
            finished = await _wait_for_terminal(service, job.id)
            assert finished.status is JobStatus.COMPLETED

        assert model.max_concurrent <= 2
        assert model.max_concurrent >= 2
    finally:
        await service.stop()


async def test_get_missing_job_raises_not_found() -> None:
    service = JobService(repository=FakeJobRepository(), model=FakeMLModel())
    with pytest.raises(JobNotFoundError):
        await service.get_job("non-existent-id")


@pytest.mark.parametrize("bad_size", [0, 6])
async def test_submit_job_validates_batch_size(
    bad_size: int,
    iris_item_factory: Callable[..., IrisFeatures],
) -> None:
    service = JobService(
        repository=FakeJobRepository(),
        model=FakeMLModel(),
        max_batch_size=5,
    )
    with pytest.raises(ValueError, match="Batch size"):
        await service.submit_job([iris_item_factory() for _ in range(bad_size)])


@pytest.mark.parametrize(
    ("worker_count", "max_batch_size"),
    [(0, 10), (1, 0)],
)
def test_service_init_rejects_invalid_limits(
    worker_count: int,
    max_batch_size: int,
) -> None:
    with pytest.raises(ValueError):
        JobService(
            repository=FakeJobRepository(),
            model=FakeMLModel(),
            worker_count=worker_count,
            max_batch_size=max_batch_size,
        )
