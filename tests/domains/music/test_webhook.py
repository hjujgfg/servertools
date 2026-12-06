from pathlib import Path

from fastapi.testclient import TestClient

from servertools.core.config import Settings, get_settings
from servertools.domains.music.repository import (
    SqliteScrobbleRepository,
    SqliteTrackTagRepository,
)
from servertools.domains.music.router import get_scrobble_service, get_track_tag_service
from servertools.domains.music.scrobble_service import ScrobbleService
from servertools.domains.music.tag_service import TrackTagService
from servertools.main import create_app


def _make_client(tmp_path: Path, *, api_key: str = "secret") -> TestClient:
    app = create_app()
    db_file = tmp_path / "webhook.db"
    scrobble_service = ScrobbleService(SqliteScrobbleRepository(db_file))
    tag_service = TrackTagService(SqliteTrackTagRepository(db_file))
    app.dependency_overrides[get_scrobble_service] = lambda: scrobble_service
    app.dependency_overrides[get_track_tag_service] = lambda: tag_service
    app.dependency_overrides[get_settings] = lambda: Settings(
        api_key=api_key, db_path=str(db_file)
    )
    return TestClient(app)


def test_webhook_auth_via_query_or_header(tmp_path: Path) -> None:
    client = _make_client(tmp_path, api_key="secret")
    payload = {"eventName": "nowplaying", "data": {}}

    assert client.post("/api/v1/music/webhooks/web-scrobbler", json=payload).status_code == 401
    assert (
        client.post(
            "/api/v1/music/webhooks/web-scrobbler",
            params={"api_key": "wrong"},
            json=payload,
        ).status_code
        == 401
    )
    ok_query = client.post(
        "/api/v1/music/webhooks/web-scrobbler",
        params={"api_key": "secret"},
        json=payload,
    )
    assert ok_query.status_code == 200
    assert ok_query.json() == {"status": "ignored", "event": "nowplaying", "processed": 0}

    ok_header = client.post(
        "/api/v1/music/webhooks/web-scrobbler",
        headers={"X-API-Key": "secret"},
        json=payload,
    )
    assert ok_header.status_code == 200


def test_webhook_loved_toggles_liked_tag(tmp_path: Path) -> None:
    client = _make_client(tmp_path, api_key="secret")
    auth_hdr = {"X-API-Key": "secret"}

    love_payload = {
        "eventName": "loved",
        "time": 1796580000000,
        "data": {
            "isLoved": True,
            "song": {
                "parsed": {"artist": "Radiohead - Topic", "track": "Idioteque (Official)"},
                "processed": {"artist": "Radiohead", "track": "Idioteque"},
            },
        },
    }
    resp_love = client.post(
        "/api/v1/music/webhooks/web-scrobbler",
        params={"api_key": "secret"},
        json=love_payload,
    )
    assert resp_love.status_code == 200
    assert resp_love.json() == {"status": "ok", "event": "loved", "processed": 1}

    liked = client.get("/api/v1/music/tracks/tags", headers=auth_hdr, params={"tag": "liked"})
    assert len(liked.json()) == 1
    assert liked.json()[0]["artist"] == "Radiohead"
    assert liked.json()[0]["track"] == "Idioteque"

    # Unlove via isLoved: false removes the 'liked' tag
    unlove_payload = {
        "eventName": "loved",
        "time": 1796580010000,
        "data": {
            "isLoved": False,
            "song": {
                "processed": {"artist": "Radiohead", "track": "Idioteque"},
            },
        },
    }
    resp_unlove = client.post(
        "/api/v1/music/webhooks/web-scrobbler",
        params={"api_key": "secret"},
        json=unlove_payload,
    )
    assert resp_unlove.status_code == 200
    liked_after = client.get(
        "/api/v1/music/tracks/tags", headers=auth_hdr, params={"tag": "liked"}
    )
    assert liked_after.json() == []


def test_webhook_scrobble_single_and_batch(tmp_path: Path) -> None:
    client = _make_client(tmp_path, api_key="secret")
    auth_hdr = {"X-API-Key": "secret"}

    batch_payload = {
        "eventName": "scrobble",
        "time": 1796580000000,
        "data": {
            "currentlyPlaying": True,
            "songs": [
                {
                    "parsed": {"artist": "Tool", "track": "Lateralus", "album": "Lateralus"},
                    "processed": {"artist": "Tool", "track": "Lateralus"},
                    "metadata": {"startTimestamp": 1796579900},
                },
                {
                    "parsed": {"artist": "Portishead", "track": "Roads"},
                    "metadata": {"startTimestamp": 1796579950},
                },
            ],
        },
    }
    resp = client.post(
        "/api/v1/music/webhooks/web-scrobbler",
        params={"api_key": "secret"},
        json=batch_payload,
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "event": "scrobble", "processed": 2}

    stored = client.get("/api/v1/music/scrobbles", headers=auth_hdr).json()
    assert [s["artist"] for s in stored] == ["Portishead", "Tool"]
    assert stored[1]["album"] == "Lateralus"
