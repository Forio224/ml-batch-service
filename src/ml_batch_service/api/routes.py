from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from ml_batch_service.api.schemas import (
    CreateJobRequest,
    CreateJobResponse,
    HealthResponse,
    JobResultResponse,
    JobStatusResponse,
)
from ml_batch_service.domain.exceptions import JobNotFoundError, JobNotReadyError
from ml_batch_service.services.job_service import JobService

router = APIRouter()


def get_job_service(request: Request) -> JobService:
    """Resolve the active JobService instance from FastAPI application state.

    Args:
        request: Incoming FastAPI request.

    Returns:
        Configured JobService instance.
    """
    service = request.app.state.job_service
    if not isinstance(service, JobService):
        raise RuntimeError("JobService is not initialized on application state")
    return service


JobServiceDep = Annotated[JobService, Depends(get_job_service)]


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    """Return service liveness status.

    Returns:
        HealthResponse indicating the service is running.
    """
    return HealthResponse(status="ok")


@router.post(
    "/api/v1/jobs",
    response_model=CreateJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["jobs"],
)
async def create_job(
    payload: CreateJobRequest,
    service: JobServiceDep,
) -> CreateJobResponse:
    """Accept a batch of Iris items and enqueue an asynchronous prediction job.

    Args:
        payload: Validated batch request with 1 to 1000 items.
        service: Active JobService dependency.

    Returns:
        Job identifier and initial PENDING status.
    """
    items = [item.to_domain() for item in payload.items]
    try:
        job = await service.submit_job(items)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    return CreateJobResponse(job_id=job.id, status=job.status)


@router.get(
    "/api/v1/jobs",
    response_model=list[JobStatusResponse],
    tags=["jobs"],
)
async def list_jobs(service: JobServiceDep) -> list[JobStatusResponse]:
    """Return metadata for all jobs ordered by creation time descending.

    Args:
        service: Active JobService dependency.

    Returns:
        List of job status summaries without raw inputs or predictions.
    """
    summaries = await service.list_jobs()
    return [JobStatusResponse.from_summary(summary) for summary in summaries]


@router.get(
    "/api/v1/jobs/{job_id}",
    response_model=JobStatusResponse,
    tags=["jobs"],
)
async def get_job_status(
    job_id: str,
    service: JobServiceDep,
) -> JobStatusResponse:
    """Return current status and timestamps for a single job.

    Args:
        job_id: Unique job identifier.
        service: Active JobService dependency.

    Returns:
        Current job metadata and optional error message.
    """
    try:
        job = await service.get_job(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return JobStatusResponse.from_job(job)


@router.get(
    "/api/v1/jobs/{job_id}/result",
    response_model=JobResultResponse,
    tags=["jobs"],
)
async def get_job_result(
    job_id: str,
    service: JobServiceDep,
) -> JobResultResponse:
    """Return predicted Iris species labels for a completed job.

    Args:
        job_id: Unique job identifier.
        service: Active JobService dependency.

    Returns:
        Job identifier paired with predictions in the original input order.
    """
    try:
        predictions = await service.get_job_result(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except JobNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return JobResultResponse(job_id=job_id, predictions=predictions)
