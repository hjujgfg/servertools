from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from servertools.core.config import Settings, get_settings
from servertools.core.exceptions import DomainError
from servertools.domains.music.repository import SqliteTrackTagRepository
from servertools.domains.music.router import get_track_tag_service
from servertools.domains.music.tag_service import LIKED_TAG, TrackTagService
from servertools.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    app = create_app()
    db_file = tmp_path / "tags.db"
    service = TrackTagService(SqliteTrackTagRepository(db_file))
    app.dependency_overrides[get_track_tag_service] = lambda: service
    app.dependency_overrides[get_settings] = lambda: Settings(db_path=str(db_file))
    return TestClient(app)


def test_track_tag_service_add_dedup_and_set_loved(tmp_path: Path) -> None:
    service = TrackTagService(SqliteTrackTagRepository(tmp_path / "test.db"))

    rec1, created1 = service.add_tag(artist="Radiohead", track="Idioteque", tag="  Liked ")
    rec2, created2 = service.add_tag(artist="radiohead", track="IDIOTEQUE", tag="LIKED")

    assert created1 is True
    assert created2 is False
    assert rec1.tag == LIKED_TAG
    assert rec2.tag == LIKED_TAG

    # set_loved(False) removes 'liked', second call returns False
    assert service.set_loved(artist="Radiohead", track="Idioteque", is_loved=False) is True
    assert service.set_loved(artist="Radiohead", track="Idioteque", is_loved=False) is False
    assert service.list_tags_for_track(artist="Radiohead", track="Idioteque") == []

    # set_loved(True) adds it back
    assert service.set_loved(artist="Radiohead", track="Idioteque", is_loved=True) is True
    assert len(service.list_tracks_by_tag(tag="liked")) == 1


def test_track_tag_service_rejects_blank_fields(tmp_path: Path) -> None:
    service = TrackTagService(SqliteTrackTagRepository(tmp_path / "test.db"))
    with pytest.raises(DomainError, match="Tag"):
        service.add_tag(artist="Radiohead", track="Idioteque", tag="   ")


def test_track_tags_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Add two tags to one track and one tag to another
    r1 = client.post(
        "/api/v1/music/tracks/tags",
        json={"artist": "Radiohead", "track": "Idioteque", "tag": "liked"},
    )
    assert r1.status_code == 200
    assert r1.json()["created"] is True

    r_dup = client.post(
        "/api/v1/music/tracks/tags",
        json={"artist": "radiohead", "track": "idioteque", "tag": "LIKED"},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["created"] is False

    client.post(
        "/api/v1/music/tracks/tags",
        json={"artist": "Radiohead", "track": "Idioteque", "tag": "late-night"},
    )
    client.post(
        "/api/v1/music/tracks/tags",
        json={"artist": "Tool", "track": "Lateralus", "tag": "liked"},
    )

    # Query by tag
    by_tag = client.get("/api/v1/music/tracks/tags", params={"tag": "liked"})
    assert by_tag.status_code == 200
    assert {item["artist"] for item in by_tag.json()} == {"Radiohead", "Tool"}

    # Query by artist + track
    by_track = client.get(
        "/api/v1/music/tracks/tags",
        params={"artist": "Radiohead", "track": "Idioteque"},
    )
    assert by_track.status_code == 200
    assert {item["tag"] for item in by_track.json()} == {"liked", "late-night"}

    # Missing filter params -> 400 domain_error
    bad = client.get("/api/v1/music/tracks/tags")
    assert bad.status_code == 400
    assert bad.json()["error"] == "domain_error"

    # Delete tag
    deleted = client.delete(
        "/api/v1/music/tracks/tags",
        params={"artist": "Radiohead", "track": "Idioteque", "tag": "liked"},
    )
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True}

    deleted_again = client.delete(
        "/api/v1/music/tracks/tags",
        params={"artist": "Radiohead", "track": "Idioteque", "tag": "liked"},
    )
    assert deleted_again.status_code == 200
    assert deleted_again.json() == {"deleted": False}
