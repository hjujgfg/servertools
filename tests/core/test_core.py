import logging

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from servertools.core.config import Settings, get_settings
from servertools.core.exceptions import NotFoundError, UpstreamError, register_exception_handlers
from servertools.core.security import verify_api_key


def test_domain_exception_maps_to_http_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/boom")
    def boom() -> None:
        raise NotFoundError("thing missing")

    @app.get("/upstream")
    def upstream() -> None:
        raise UpstreamError("met.ie timed out")

    client = TestClient(app)
    with caplog.at_level(logging.WARNING, logger="servertools.exceptions"):
        resp_404 = client.get("/boom")
        resp_502 = client.get("/upstream")

    assert resp_404.status_code == 404
    assert resp_404.json() == {"error": "not_found", "detail": "thing missing"}
    assert resp_502.status_code == 502
    assert resp_502.json() == {"error": "upstream_error", "detail": "met.ie timed out"}

    assert any(
        r.levelno == logging.WARNING and "thing missing" in r.message for r in caplog.records
    )
    assert any(
        r.levelno == logging.ERROR and "met.ie timed out" in r.message for r in caplog.records
    )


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
