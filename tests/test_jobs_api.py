import uuid
from dataclasses import replace
from datetime import UTC, datetime

from fastapi.testclient import TestClient
from temporalio.exceptions import WorkflowAlreadyStartedError

from app.main import app
from app.repositories.jobs import IdempotencyConflictError, Job
from app.routers.jobs import get_jobs_repository, get_temporal


class JobsRepositoryStub:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}

    def create_or_get(
        self,
        idempotency_key: str,
        text: str | None = None,
        document_ids: list[uuid.UUID] | None = None,
        hint: str | None = None,
    ) -> Job:
        if idempotency_key not in self.jobs:
            job_id = uuid.uuid4()
            now = datetime.now(UTC)
            self.jobs[idempotency_key] = Job(
                id=job_id,
                idempotency_key=idempotency_key,
                request_hash="hash",
                input_text=text or "",
                workflow_id=f"job-{job_id}",
                document_ids=document_ids or [],
                hint=hint,
                status="pending",
                result=None,
                review_comments=[],
                error=None,
                revision_count=0,
                created_at=now,
                updated_at=now,
            )
        return self.jobs[idempotency_key]

    def get(self, job_id: uuid.UUID) -> Job | None:
        return next((job for job in self.jobs.values() if job.id == job_id), None)

    def update(self, job_id: uuid.UUID, status: str, **kwargs) -> Job:
        job = self.get(job_id)
        assert job is not None
        updated = replace(job, status=status, error=kwargs.get("error"))
        self.jobs[job.idempotency_key] = updated
        return updated


class TemporalStub:
    def __init__(self) -> None:
        self.workflow_ids: list[str] = []
        self.arguments: list[list] = []

    async def start_workflow(self, workflow, *, args, id, task_queue) -> None:
        if id in self.workflow_ids:
            raise WorkflowAlreadyStartedError(id, "CardGenerationWorkflow")
        self.workflow_ids.append(id)
        self.arguments.append(args)


def test_async_creation_is_idempotent() -> None:
    repository = JobsRepositoryStub()
    temporal = TemporalStub()
    app.dependency_overrides[get_jobs_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = lambda: temporal

    with TestClient(app) as client:
        first = client.post(
            "/jobs", json={"text": "Товар"}, headers={"Idempotency-Key": "key-1"}
        )
        second = client.post(
            "/jobs", json={"text": "Товар"}, headers={"Idempotency-Key": "key-1"}
        )

    app.dependency_overrides.clear()
    assert first.status_code == 202
    assert second.status_code == 202
    assert second.json() == first.json()
    assert len(temporal.workflow_ids) == 1


def test_document_job_creation_passes_document_ids_and_hint() -> None:
    repository = JobsRepositoryStub()
    temporal = TemporalStub()
    app.dependency_overrides[get_jobs_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = lambda: temporal
    document_id = uuid.uuid4()

    with TestClient(app) as client:
        response = client.post(
            "/jobs",
            json={"document_ids": [str(document_id)], "hint": "Чайник KTL-1700"},
            headers={
                "Idempotency-Key": "documents-1",
                "X-Request-ID": "request-documents-1",
            },
        )

    app.dependency_overrides.clear()
    assert response.status_code == 202
    job = next(iter(repository.jobs.values()))
    assert job.input_text == ""
    assert job.document_ids == [document_id]
    assert job.hint == "Чайник KTL-1700"
    assert temporal.arguments == [
        [
            str(job.id),
            "",
            [str(document_id)],
            "Чайник KTL-1700",
            "request-documents-1",
        ]
    ]


def test_get_job_returns_current_state() -> None:
    repository = JobsRepositoryStub()
    job = repository.create_or_get("key-2", "Товар")
    app.dependency_overrides[get_jobs_repository] = lambda: repository

    with TestClient(app) as client:
        response = client.get(f"/jobs/{job.id}")
        missing = client.get(f"/jobs/{uuid.uuid4()}")

    app.dependency_overrides.clear()
    assert response.status_code == 200
    payload = response.json()
    assert payload | {"created_at": None, "updated_at": None} == {
        "job_id": str(job.id),
        "status": "pending",
        "result": None,
        "security_report": None,
        "review_comments": [],
        "error": None,
        "revision_count": 0,
        "created_at": None,
        "updated_at": None,
    }
    assert datetime.fromisoformat(payload["created_at"]) == job.created_at
    assert datetime.fromisoformat(payload["updated_at"]) == job.updated_at
    assert missing.status_code == 404


def test_same_key_with_different_text_returns_conflict() -> None:
    class ConflictingRepository(JobsRepositoryStub):
        def create_or_get(self, idempotency_key: str, text: str, **kwargs) -> Job:
            raise IdempotencyConflictError(idempotency_key)

    temporal = TemporalStub()
    app.dependency_overrides[get_jobs_repository] = ConflictingRepository
    app.dependency_overrides[get_temporal] = lambda: temporal

    with TestClient(app) as client:
        response = client.post(
            "/jobs", json={"text": "Другой"}, headers={"Idempotency-Key": "key-3"}
        )

    app.dependency_overrides.clear()
    assert response.status_code == 409
    assert temporal.workflow_ids == []


def test_workflow_start_failure_marks_job_failed() -> None:
    class UnavailableTemporal(TemporalStub):
        async def start_workflow(self, workflow, *, args, id, task_queue) -> None:
            raise RuntimeError("secret connection details")

    repository = JobsRepositoryStub()
    app.dependency_overrides[get_jobs_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = UnavailableTemporal

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/jobs", json={"text": "Товар"}, headers={"Idempotency-Key": "key-4"}
        )

    app.dependency_overrides.clear()
    assert response.status_code == 503
    job = repository.create_or_get("key-4", "Товар")
    assert job.status == "failed"
    assert job.error == "Workflow start failed"
