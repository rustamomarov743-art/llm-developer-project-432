from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException
from temporalio.client import Client
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.service import RPCError

from app.core.config import settings
from app.repositories.jobs import IdempotencyConflictError, JobsRepository
from app.schemas.jobs import GenerateRequest, JobCreateResponse, JobResponse
from app.temporal.client import temporal_client
from app.temporal.workflows import CardGenerationWorkflow

router = APIRouter()
logger = structlog.get_logger()


def get_jobs_repository() -> JobsRepository:
    return JobsRepository()


async def get_temporal() -> Client:
    return await temporal_client()


@router.post("/jobs", status_code=202)
async def create_job(
    request: GenerateRequest,
    repository: Annotated[JobsRepository, Depends(get_jobs_repository)],
    temporal: Annotated[Client, Depends(get_temporal)],
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1)],
) -> JobCreateResponse:
    try:
        job = repository.create_or_get(
            idempotency_key,
            request.text,
            document_ids=request.document_ids,
            hint=request.hint,
        )
    except IdempotencyConflictError:
        raise HTTPException(
            409, "Idempotency key belongs to a different request"
        ) from None

    request_id = structlog.contextvars.get_contextvars().get("request_id")
    structlog.contextvars.bind_contextvars(job_id=str(job.id))
    logger.info("job_created", status=job.status)

    try:
        await temporal.start_workflow(
            CardGenerationWorkflow.run,
            args=[
                str(job.id),
                job.input_text,
                [str(document_id) for document_id in job.document_ids] or None,
                job.hint,
                request_id,
            ],
            id=job.workflow_id,
            task_queue=settings.temporal_task_queue,
        )
    except WorkflowAlreadyStartedError:
        pass
    except (RPCError, RuntimeError):
        repository.update(job.id, "failed", error="Workflow start failed")
        raise HTTPException(503, "Workflow start failed") from None
    return JobCreateResponse(job_id=job.id, status=job.status)


@router.get("/jobs/{job_id}")
def get_job(
    job_id: UUID,
    repository: Annotated[JobsRepository, Depends(get_jobs_repository)],
) -> JobResponse:
    job = repository.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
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
