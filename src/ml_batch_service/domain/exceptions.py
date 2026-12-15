from ml_batch_service.domain.models import JobStatus


class DomainError(Exception):
    """Custom class for domain exceptions."""


class JobNotFoundError(DomainError):
    """Exception for not founded job by id."""

    def __init__(self, job_id: str) -> None:
        """Initialize error for missing job id."""
        self.job_id = job_id
        super().__init__(f"Job with {job_id} not found")


class JobNotReadyError(DomainError):
    """Exception for not ready job."""

    def __init__(self, job_id: str, status: JobStatus) -> None:
        """Initialize error when job is not ready, returns the current status."""
        self.job_id = job_id
        self.status = status
        super().__init__(f"Job {job_id} is not ready yet, current status: {status}")
