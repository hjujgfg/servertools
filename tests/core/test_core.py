from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from servertools.core.config import Settings, get_settings
from servertools.core.exceptions import NotFoundError, register_exception_handlers
from servertools.core.security import verify_api_key


def test_domain_exception_maps_to_http() -> None:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/boom")
    def boom() -> None:
        raise NotFoundError("thing missing")

    resp = TestClient(app).get("/boom")
    assert resp.status_code == 404
    assert resp.json() == {"error": "not_found", "detail": "thing missing"}


def test_api_key_enforced_when_configured() -> None:
    app = FastAPI()
    app.dependency_overrides[get_settings] = lambda: Settings(api_key="supersecret")

    @app.get("/secret", dependencies=[Depends(verify_api_key)])
    def secret() -> dict[str, bool]:
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/secret").status_code == 401
    assert client.get("/secret", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/secret", headers={"X-API-Key": "supersecret"}).status_code == 200


def test_dark_swagger_docs(client: TestClient) -> None:
    resp = client.get("/docs")
    assert resp.status_code == 200
    assert "invert(88%)" in resp.text
