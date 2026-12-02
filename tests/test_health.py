from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from psycopg import OperationalError

from app.main import app
from app.routers import health as health_router


def test_health_reports_liveness() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_reports_active_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    @contextmanager
    def fake_connection():
        conn = SimpleNamespace(
            execute=lambda query: SimpleNamespace(fetchone=lambda: (True,))
        )
        yield conn

    monkeypatch.setattr(health_router, "connection", fake_connection, raising=False)

    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok", "vector": True}


def test_readiness_fails_when_database_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @contextmanager
    def failed_connection():
        raise OperationalError("database is unavailable")
        yield

    monkeypatch.setattr(health_router, "connection", failed_connection)

    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "database": "unavailable",
        "vector": False,
    }
