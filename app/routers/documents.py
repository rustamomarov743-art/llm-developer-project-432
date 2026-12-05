import hashlib
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from temporalio.client import Client
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.service import RPCError

from app.core.config import settings
from app.repositories.documents import DocumentsRepository
from app.schemas.documents import DocumentCreateResponse, DocumentResponse
from app.temporal.client import temporal_client
from app.temporal.workflows import DocumentProcessingWorkflow

router = APIRouter()
_ALLOWED_SUFFIXES = {".pdf", ".docx", ".xlsx"}


def get_documents_repository() -> DocumentsRepository:
    return DocumentsRepository()


async def get_temporal() -> Client:
    return await temporal_client()


def _save_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)


@router.post("/documents", status_code=202)
async def upload_document(
    file: UploadFile,
    repository: Annotated[DocumentsRepository, Depends(get_documents_repository)],
    temporal: Annotated[Client, Depends(get_temporal)],
) -> DocumentCreateResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        raise HTTPException(415, "Only PDF, DOCX and XLSX files are supported")

    content = await file.read(settings.document_max_upload_bytes + 1)
    if len(content) > settings.document_max_upload_bytes:
        raise HTTPException(413, "File exceeds the 10 MiB limit")

    content_hash = hashlib.sha256(content).hexdigest()
    path = settings.document_upload_dir / f"{content_hash}{suffix}"
    await run_in_threadpool(_save_file, path, content)
    document = await run_in_threadpool(
        repository.create_or_get,
        content_hash,
        Path(file.filename or "").name,
        str(path),
    )

    try:
        await temporal.start_workflow(
            DocumentProcessingWorkflow.run,
            args=[str(document.id)],
            id=document.workflow_id,
            task_queue=settings.temporal_task_queue,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
        )
    except WorkflowAlreadyStartedError:
        pass
    except (RPCError, RuntimeError):
        await run_in_threadpool(
            repository.update_status,
            document.id,
            "failed",
            "Workflow start failed",
        )
        raise HTTPException(503, "Workflow start failed") from None
    return DocumentCreateResponse(document_id=document.id, status=document.status)


@router.get("/documents/{document_id}")
def get_document(
    document_id: UUID,
    repository: Annotated[DocumentsRepository, Depends(get_documents_repository)],
) -> DocumentResponse:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(404, "Document not found")
    return DocumentResponse(
        document_id=document.id,
        filename=document.original_filename,
        status=document.status,
        fragment_count=document.fragment_count,
        error=document.error,
        created_at=document.created_at,
        updated_at=document.updated_at,
    )
