from datetime import datetime
from typing import Self

from pydantic import BaseModel, Field

from ml_batch_service.domain.models import IrisFeatures, Job, JobStatus, JobSummary


class IrisItemSchema(BaseModel):
    """Input feature vector for a single Iris flower sample."""

    sepal_length: float = Field(gt=0, description="Sepal length in cm (> 0).")
    sepal_width: float = Field(gt=0, description="Sepal width in cm (> 0).")
    petal_length: float = Field(gt=0, description="Petal length in cm (> 0).")
    petal_width: float = Field(gt=0, description="Petal width in cm (> 0).")

    def to_domain(self) -> IrisFeatures:
        """Convert validated API schema to domain IrisFeatures entity.

        Returns:
            Immutable IrisFeatures dataclass instance.
        """
        return IrisFeatures(
            sepal_length=self.sepal_length,
            sepal_width=self.sepal_width,
            petal_length=self.petal_length,
            petal_width=self.petal_width,
        )


class CreateJobRequest(BaseModel):
    """Payload for submitting a batch of Iris items for prediction."""

    items: list[IrisItemSchema] = Field(
        min_length=1,
        max_length=1000,
        description="Batch of 1 to 1000 Iris feature objects.",
    )


class CreateJobResponse(BaseModel):
    """Response returned immediately when a job is accepted."""

    job_id: str
    status: JobStatus


class JobStatusResponse(BaseModel):
    """Metadata and current execution status of a batch job."""

    job_id: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    error: str | None = None

    @classmethod
    def from_job(cls, job: Job) -> Self:
        """Build a JobStatusResponse from a full Job entity.

        Args:
            job: Domain Job entity.

        Returns:
            Serialized job status schema.
        """
        return cls(
            job_id=job.id,
            status=job.status,
            created_at=job.created_at,
            updated_at=job.updated_at,
            error=job.error,
        )

    @classmethod
    def from_summary(cls, summary: JobSummary) -> Self:
        """Build a JobStatusResponse from a JobSummary projection.

        Args:
            summary: Domain JobSummary projection.

        Returns:
            Serialized job status schema.
        """
        return cls(
            job_id=summary.id,
            status=summary.status,
            created_at=summary.created_at,
            updated_at=summary.updated_at,
            error=summary.error,
        )


class JobResultResponse(BaseModel):
    """Predictions returned for a completed batch job."""

    job_id: str
    predictions: list[str]


class HealthResponse(BaseModel):
    """Service liveness response."""

    status: str = "ok"
