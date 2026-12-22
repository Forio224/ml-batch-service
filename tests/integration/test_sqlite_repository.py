from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ml_batch_service.domain.models import IrisFeatures, Job, JobStatus
from ml_batch_service.infrastructure.storage.sqlite_repo import SqliteJobRepository


async def test_sqlite_repository_crud_and_ordering(
    tmp_path: Path,
    iris_item_factory: Callable[..., IrisFeatures],
) -> None:
    repo = SqliteJobRepository(tmp_path / "jobs.db")
    t1 = datetime.now(UTC)
    t2 = t1 + timedelta(seconds=5)

    await repo.connect()
    try:
        job1 = Job(
            id="job-1",
            status=JobStatus.PENDING,
            items=[iris_item_factory()],
            created_at=t1,
            updated_at=t1,
        )
        job2 = Job(
            id="job-2",
            status=JobStatus.PENDING,
            items=[iris_item_factory(sepal_length=6.1)],
            created_at=t2,
            updated_at=t2,
        )
        await repo.create(job1)
        await repo.create(job2)

        fetched = await repo.get("job-1")
        assert fetched is not None
        assert fetched.id == "job-1"
        assert fetched.status is JobStatus.PENDING
        assert fetched.items == job1.items
        assert await repo.get("missing") is None

        await repo.update_status("job-1", JobStatus.COMPLETED, result=["setosa"])
        updated = await repo.get("job-1")
        assert updated is not None
        assert updated.status is JobStatus.COMPLETED
        assert updated.result == ["setosa"]

        summaries = await repo.list_all()
        assert [s.id for s in summaries] == ["job-2", "job-1"]
    finally:
        await repo.close()


async def test_sqlite_repository_fail_interrupted_only_updates_unfinished(
    tmp_path: Path,
    iris_item_factory: Callable[..., IrisFeatures],
) -> None:
    repo = SqliteJobRepository(tmp_path / "restart.db")
    now = datetime.now(UTC)

    await repo.connect()
    try:
        for job_id, status_val in (
            ("p", JobStatus.PENDING),
            ("r", JobStatus.RUNNING),
            ("c", JobStatus.COMPLETED),
            ("f", JobStatus.FAILED),
        ):
            await repo.create(
                Job(
                    id=job_id,
                    status=status_val,
                    items=[iris_item_factory()],
                    created_at=now,
                    updated_at=now,
                    result=["setosa"] if status_val is JobStatus.COMPLETED else None,
                    error="old error" if status_val is JobStatus.FAILED else None,
                )
            )

        affected = await repo.fail_interrupted("Interrupted by service restart")
        assert affected == 2

        for job_id in ("p", "r"):
            job = await repo.get(job_id)
            assert job is not None
            assert job.status is JobStatus.FAILED
            assert job.error == "Interrupted by service restart"

        completed = await repo.get("c")
        assert completed is not None
        assert completed.status is JobStatus.COMPLETED
        assert completed.error is None

        failed = await repo.get("f")
        assert failed is not None
        assert failed.error == "old error"
    finally:
        await repo.close()
