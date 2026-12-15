from typing import Protocol

from ml_batch_service.domain.models import IrisFeatures, Job, JobStatus, JobSummary


class JobRepository(Protocol):
    """Contract for domins."""

    async def create(self, job: Job) -> None:
        """Create job."""
        ...

    async def get(self, job_id: str) -> Job | None:
        """Get current job by id."""
        ...

    async def list_all(self) -> list[JobSummary]:
        """See current list jobs."""
        ...

    async def update_status(
        self,
        job_id: str,
        status: JobStatus,
        result: list[str] | None = None,
        error: str | None = None,
    ) -> None:
        """Update status job."""
        ...

    async def fail_interrupted(self, reason: str) -> int:
        """Fail when work with job."""
        ...


class MLModel(Protocol):
    """Contract for work with ML model."""

    def predict(self, items: list[IrisFeatures]) -> list[str]:
        """Predict job with list items."""
        ...
