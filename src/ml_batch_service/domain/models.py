from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class JobStatus(StrEnum):
    """Job status for query."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class IrisFeatures:
    """Iris class attributes."""

    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

    def __post_init__(self) -> None:
        """Validate that all feature values are positive."""
        for name, value in (
            ("sepal_length", self.sepal_length),
            ("sepal_width", self.sepal_width),
            ("petal_length", self.petal_length),
            ("petal_width", self.petal_width),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")


@dataclass(frozen=True)
class JobSummary:
    """Object for list jobs."""

    id: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    error: str | None = None


@dataclass
class Job:
    """Class for jobs and result query."""

    id: str
    status: JobStatus
    items: list[IrisFeatures]
    created_at: datetime
    updated_at: datetime
    result: list[str] | None = None
    error: str | None = None
