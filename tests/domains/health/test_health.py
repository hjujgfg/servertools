from fastapi.testclient import TestClient

from servertools.domains.health.service import HealthService


def test_health_service_pure() -> None:
    service = HealthService(app_name="test-app", app_env="test")
    snapshot = service.check()
    assert snapshot.status == "ok"
    assert snapshot.app == "test-app"
    assert snapshot.env == "test"


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app"] == "servertools"
