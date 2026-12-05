from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from temporalio.client import Client

from app.repositories.jobs import Job, JobsRepository
from app.routers.jobs import get_jobs_repository
from app.schemas.jobs import JobResponse
from app.temporal.client import temporal_client

router = APIRouter()


async def get_temporal() -> Client:
    return await temporal_client()


def to_response(job: Job) -> JobResponse:
    return JobResponse(
        job_id=job.id,
        status=job.status,
        result=job.result,
        security_report=job.security_report,
        review_comments=job.review_comments,
        error=job.error,
        revision_count=job.revision_count,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


@router.post("/workflows/{job_id}/confirm")
async def confirm_job(
    job_id: UUID,
    repository: Annotated[JobsRepository, Depends(get_jobs_repository)],
    temporal: Annotated[Client, Depends(get_temporal)],
) -> JobResponse:
    job = repository.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    if job.status != "awaiting_confirmation":
        raise HTTPException(409, "Job is not awaiting confirmation")

    handle = temporal.get_workflow_handle(job.workflow_id)
    await handle.signal("confirm")
    await handle.result()
    completed = repository.get(job_id)
    if completed is None:
        raise HTTPException(404, "Job not found")
    return to_response(completed)


@router.post("/workflows/{job_id}/reject")
async def reject_job(
    job_id: UUID,
    repository: Annotated[JobsRepository, Depends(get_jobs_repository)],
    temporal: Annotated[Client, Depends(get_temporal)],
) -> JobResponse:
    job = repository.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    if job.status != "awaiting_confirmation":
        raise HTTPException(409, "Job is not awaiting confirmation")

    handle = temporal.get_workflow_handle(job.workflow_id)
    await handle.signal("reject")
    await handle.result()
    rejected = repository.get(job_id)
    if rejected is None:
        raise HTTPException(404, "Job not found")
    return to_response(rejected)
