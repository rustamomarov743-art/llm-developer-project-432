import uuid
from dataclasses import replace
from datetime import UTC, datetime

from fastapi.testclient import TestClient

from app.main import app
from app.repositories.jobs import Job
from app.routers.jobs import get_jobs_repository
from app.routers.workflows import get_temporal


def make_job(status: str) -> Job:
    job_id = uuid.uuid4()
    now = datetime.now(UTC)
    return Job(
        id=job_id,
        idempotency_key="key",
        request_hash="hash",
        input_text="Товар",
        workflow_id=f"job-{job_id}",
        status=status,
        result={"title": "Черновик"},
        review_comments=[],
        error=None,
        revision_count=0,
        created_at=now,
        updated_at=now,
    )


class RepositoryStub:
    def __init__(self, job: Job | None) -> None:
        self.job = job

    def get(self, job_id: uuid.UUID) -> Job | None:
        return self.job if self.job and self.job.id == job_id else None

    def update(self, job_id: uuid.UUID, status: str, **kwargs) -> Job:
        assert self.job is not None
        self.job = replace(self.job, status=status, updated_at=datetime.now(UTC))
        return self.job


class HandleStub:
    def __init__(self) -> None:
        self.signal_name: str | None = None
        self.repository: RepositoryStub | None = None

    async def signal(self, name) -> None:
        self.signal_name = name

    async def result(self) -> str:
        status = "completed" if self.signal_name == "confirm" else "rejected"
        if self.repository is not None:
            self.repository.job = replace(self.repository.job, status=status)
        return status


class TemporalStub:
    def __init__(self) -> None:
        self.handle = HandleStub()

    def get_workflow_handle(self, workflow_id: str) -> HandleStub:
        return self.handle


def test_confirm_signal_completes_waiting_job() -> None:
    job = make_job("awaiting_confirmation")
    repository = RepositoryStub(job)
    temporal = TemporalStub()
    temporal.handle.repository = repository
    app.dependency_overrides[get_jobs_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = lambda: temporal

    with TestClient(app) as client:
        response = client.post(f"/workflows/{job.id}/confirm")

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert temporal.handle.signal_name == "confirm"


def test_reject_signal_rejects_waiting_job() -> None:
    job = make_job("awaiting_confirmation")
    repository = RepositoryStub(job)
    temporal = TemporalStub()
    temporal.handle.repository = repository
    app.dependency_overrides[get_jobs_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = lambda: temporal

    with TestClient(app) as client:
        response = client.post(f"/workflows/{job.id}/reject")

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["status"] == "rejected"
    assert temporal.handle.signal_name == "reject"


def test_signal_requires_existing_waiting_job() -> None:
    job = make_job("pending")
    repository = RepositoryStub(job)
    temporal = TemporalStub()
    temporal.handle.repository = repository
    app.dependency_overrides[get_jobs_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = lambda: temporal

    with TestClient(app) as client:
        conflict = client.post(f"/workflows/{job.id}/confirm")
        missing = client.post(f"/workflows/{uuid.uuid4()}/confirm")

    app.dependency_overrides.clear()
    assert conflict.status_code == 409
    assert missing.status_code == 404
    assert temporal.handle.signal_name is None


def test_workflow_owns_final_status() -> None:
    class WorkflowOwnedRepository(RepositoryStub):
        def update(self, job_id: uuid.UUID, status: str, **kwargs) -> Job:
            raise AssertionError("HTTP handler must not write workflow status")

    repository = WorkflowOwnedRepository(make_job("awaiting_confirmation"))
    temporal = TemporalStub()
    temporal.handle.repository = repository
    app.dependency_overrides[get_jobs_repository] = lambda: repository
    app.dependency_overrides[get_temporal] = lambda: temporal

    with TestClient(app) as client:
        response = client.post(f"/workflows/{repository.job.id}/confirm")

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
