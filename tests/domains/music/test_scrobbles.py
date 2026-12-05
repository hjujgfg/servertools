from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from servertools.core.config import Settings, get_settings
from servertools.domains.music.repository import SqliteScrobbleRepository
from servertools.domains.music.router import get_scrobble_service
from servertools.domains.music.scrobble_service import ScrobbleService
from servertools.main import create_app


def _make_app_with_db(tmp_path: Path, *, api_key: str = "") -> TestClient:
    app = create_app()
    db_file = tmp_path / "scrobbles.db"
    service = ScrobbleService(SqliteScrobbleRepository(db_file))
    app.dependency_overrides[get_scrobble_service] = lambda: service
    app.dependency_overrides[get_settings] = lambda: Settings(
        api_key=api_key,
        db_path=str(db_file),
        lastfm_username="tester",
    )
    return TestClient(app)


def test_sqlite_repository_deduplicates_case_insensitively(tmp_path: Path) -> None:
    repo = SqliteScrobbleRepository(tmp_path / "test.db")
    ts = datetime(2026, 12, 5, 14, 30, 0, tzinfo=UTC)

    rec1, created1 = repo.add(artist="Radiohead", track="Idioteque", played_at=ts, album="Kid A")
    rec2, created2 = repo.add(artist="radiohead", track="IDIOTEQUE", played_at=ts)

    assert created1 is True
    assert created2 is False
    assert rec1.id == rec2.id
    assert len(repo.list_recent()) == 1


def test_personal_scrobble_endpoints(tmp_path: Path) -> None:
    client = _make_app_with_db(tmp_path)

    # ISO-8601 timestamp
    resp1 = client.post(
        "/api/v1/music/scrobbles",
        json={
            "artist": "Radiohead",
            "track": "Idioteque",
            "album": "Kid A",
            "timestamp": "2026-12-05T14:30:00Z",
        },
    )
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["artist"] == "Radiohead"
    assert body1["track"] == "Idioteque"
    assert body1["created"] is True

    # Duplicate returns created=False with same id
    resp_dup = client.post(
        "/api/v1/music/scrobbles",
        json={
            "artist": "Radiohead",
            "track": "Idioteque",
            "timestamp": "2026-12-05T14:30:00Z",
        },
    )
    assert resp_dup.status_code == 200
    assert resp_dup.json()["created"] is False
    assert resp_dup.json()["id"] == body1["id"]

    # Unix epoch timestamp (later than first)
    resp2 = client.post(
        "/api/v1/music/scrobbles",
        json={
            "artist": "Boards of Canada",
            "track": "Roygbiv",
            "timestamp": 1796482000,
        },
    )
    assert resp2.status_code == 200
    assert resp2.json()["created"] is True

    # List recent returns newest first
    recent = client.get("/api/v1/music/scrobbles", params={"limit": 10})
    assert recent.status_code == 200
    items = recent.json()
    assert [i["artist"] for i in items] == ["Boards of Canada", "Radiohead"]


def test_listenbrainz_validate_token(tmp_path: Path) -> None:
    client = _make_app_with_db(tmp_path, api_key="secret123")

    valid_hdr = client.get("/1/validate-token", headers={"Authorization": "Token secret123"})
    assert valid_hdr.status_code == 200
    assert valid_hdr.json()["valid"] is True
    assert valid_hdr.json()["user_name"] == "tester"

    valid_qry = client.get("/1/validate-token", params={"token": "secret123"})
    assert valid_qry.status_code == 200
    assert valid_qry.json()["valid"] is True

    invalid = client.get("/1/validate-token", headers={"Authorization": "Token nope"})
    assert invalid.status_code == 200
    assert invalid.json()["valid"] is False


def test_listenbrainz_submit_listens_single_import_and_playing_now(tmp_path: Path) -> None:
    client = _make_app_with_db(tmp_path, api_key="secret123")
    auth_lb = {"Authorization": "Token secret123"}
    auth_v1 = {"X-API-Key": "secret123"}

    # Rejects missing/bad token
    unauth = client.post(
        "/1/submit-listens",
        json={
            "listen_type": "single",
            "payload": [
                {
                    "listened_at": 1796481000,
                    "track_metadata": {"artist_name": "Tool", "track_name": "Lateralus"},
                }
            ],
        },
    )
    assert unauth.status_code == 401

    # playing_now returns ok without storing
    now_playing = client.post(
        "/1/submit-listens",
        headers=auth_lb,
        json={
            "listen_type": "playing_now",
            "payload": [
                {
                    "track_metadata": {
                        "artist_name": "Tool",
                        "track_name": "Lateralus",
                        "additional_info": {"media_player": "YouTube Music"},
                    }
                }
            ],
        },
    )
    assert now_playing.status_code == 200
    assert now_playing.json() == {"status": "ok"}
    assert client.get("/api/v1/music/scrobbles", headers=auth_v1).json() == []

    # single listen stores track (with extra additional_info ignored cleanly)
    single = client.post(
        "/1/submit-listens",
        headers=auth_lb,
        json={
            "listen_type": "single",
            "payload": [
                {
                    "listened_at": 1796481000,
                    "track_metadata": {
                        "artist_name": "Tool",
                        "track_name": "Lateralus",
                        "release_name": "Lateralus",
                        "additional_info": {"submission_client": "Pano Scrobbler"},
                    },
                }
            ],
        },
    )
    assert single.status_code == 200
    assert single.json() == {"status": "ok"}

    # import batch stores multiple tracks
    batch = client.post(
        "/1/submit-listens",
        headers=auth_lb,
        json={
            "listen_type": "import",
            "payload": [
                {
                    "listened_at": 1796481100,
                    "track_metadata": {"artist_name": "Massive Attack", "track_name": "Teardrop"},
                },
                {
                    "listened_at": 1796481200,
                    "track_metadata": {"artist_name": "Portishead", "track_name": "Roads"},
                },
            ],
        },
    )
    assert batch.status_code == 200

    stored = client.get("/api/v1/music/scrobbles", headers=auth_v1).json()
    assert [s["artist"] for s in stored] == ["Portishead", "Massive Attack", "Tool"]
    assert stored[2]["album"] == "Lateralus"
