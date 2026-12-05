import uuid
from dataclasses import replace
from datetime import UTC, datetime

from fastapi.testclient import TestClient
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError

from app.core.config import settings
from app.main import app
from app.repositories.documents import Document
from app.routers.documents import get_documents_repository, get_temporal


class DocumentsRepositoryStub:
    def __init__(self) -> None:
        self.documents: dict[str, Document] = {}

    def create_or_get(
        self, content_hash: str, original_filename: str, storage_path: str
    ) -> Document:
        if content_hash not in self.documents:
            document_id = uuid.uuid4()
            now = datetime.now(UTC)
            self.documents[content_hash] = Document(
                id=document_id,
                content_hash=content_hash,
                original_filename=original_filename,
                storage_path=storage_path,
                workflow_id=f"document-{document_id}",
                status="new",
                error=None,
                created_at=now,
                updated_at=now,
                fragment_count=0,
            )
        return self.documents[content_hash]

    def get(self, document_id: uuid.UUID) -> Document | None:
        return next(
            (
                document
                for document in self.documents.values()
                if document.id == document_id
            ),
            None,
        )

    def update_status(
        self, document_id: uuid.UUID, status: str, error: str | None = None
    ) -> Document:
        document = self.get(document_id)
        assert document is not None
        updated = replace(document, status=status, error=error)
        self.documents[document.content_hash] = updated
        return updated


class TemporalStub:
    def __init__(self) -> None:
        self.workflow_ids: list[str] = []
        self.reuse_policies: list[WorkflowIDReusePolicy | None] = []

    async def start_workflow(
        self, workflow, *, args, id, task_queue, id_reuse_policy=None
    ) -> None:
        if id in self.workflow_ids:
            raise WorkflowAlreadyStartedError(id, "DocumentProcessingWorkflow")
        self.workflow_ids.append(id)
        self.reuse_policies.append(id_reuse_policy)


def test_document_upload_is_idempotent(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "document_upload_dir", tmp_path)
    repository = DocumentsRepositoryStub()
    temporal = TemporalStub()
    app.dependency_overrides[get_documents_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = lambda: temporal

    with TestClient(app) as client:
        first = client.post(
            "/documents",
            files={"file": ("manual.pdf", b"pdf-content", "application/pdf")},
        )
        second = client.post(
            "/documents",
            files={"file": ("renamed.pdf", b"pdf-content", "application/pdf")},
        )

    app.dependency_overrides.clear()
    assert first.status_code == 202
    assert second.status_code == 202
    assert second.json() == first.json()
    assert first.json()["status"] == "new"
    assert len(temporal.workflow_ids) == 1
    assert temporal.reuse_policies == [WorkflowIDReusePolicy.REJECT_DUPLICATE]
    assert len(list(tmp_path.iterdir())) == 1


def test_document_upload_rejects_unknown_extension_and_oversize(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "document_upload_dir", tmp_path)
    repository = DocumentsRepositoryStub()
    temporal = TemporalStub()
    app.dependency_overrides[get_documents_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = lambda: temporal

    with TestClient(app) as client:
        unsupported = client.post(
            "/documents", files={"file": ("notes.txt", b"text", "text/plain")}
        )
        monkeypatch.setattr(settings, "document_max_upload_bytes", 4)
        oversize = client.post(
            "/documents", files={"file": ("large.pdf", b"12345", "application/pdf")}
        )

    app.dependency_overrides.clear()
    assert unsupported.status_code == 415
    assert oversize.status_code == 413
    assert temporal.workflow_ids == []


def test_get_document_returns_status_and_fragment_count() -> None:
    repository = DocumentsRepositoryStub()
    document = repository.create_or_get("c" * 64, "spec.xlsx", "spec.xlsx")
    app.dependency_overrides[get_documents_repository] = lambda: repository

    with TestClient(app) as client:
        response = client.get(f"/documents/{document.id}")
        missing = client.get(f"/documents/{uuid.uuid4()}")

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() | {"created_at": None, "updated_at": None} == {
        "document_id": str(document.id),
        "filename": "spec.xlsx",
        "status": "new",
        "fragment_count": 0,
        "error": None,
        "created_at": None,
        "updated_at": None,
    }
    assert missing.status_code == 404


def test_document_workflow_start_failure_marks_document_failed(
    tmp_path, monkeypatch
) -> None:
    class UnavailableTemporal(TemporalStub):
        async def start_workflow(
            self, workflow, *, args, id, task_queue, id_reuse_policy=None
        ) -> None:
            raise RuntimeError("secret connection details")

    monkeypatch.setattr(settings, "document_upload_dir", tmp_path)
    repository = DocumentsRepositoryStub()
    app.dependency_overrides[get_documents_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = UnavailableTemporal

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/documents",
            files={"file": ("manual.pdf", b"pdf-content", "application/pdf")},
        )

    app.dependency_overrides.clear()
    assert response.status_code == 503
    document = next(iter(repository.documents.values()))
    assert document.status == "failed"
    assert document.error == "Workflow start failed"
