import asyncio
import random
from datetime import UTC, date, datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from servertools.core.config import Settings, get_settings
from servertools.core.exceptions import DomainError, NotFoundError, UpstreamError
from servertools.domains.music.client import (
    ArtistInfo,
    LastFmClient,
    RecentTrack,
    SimilarArtist,
    TrackInfo,
    clean_lastfm_bio,
)
from servertools.domains.music.router import get_music_service
from servertools.domains.music.service import MusicRecommendationService
from servertools.main import create_app


class FakeMusicClient:
    def __init__(
        self,
        similar: dict[str, list[SimilarArtist]],
        info: dict[str, ArtistInfo],
        tracks: dict[str, list[TrackInfo]],
        user_top: dict[tuple[str, str], list[str]] | None = None,
        user_recent: dict[str, list[RecentTrack]] | None = None,
    ) -> None:
        self._similar = similar
        self._info = info
        self._tracks = tracks
        self._user_top = user_top or {}
        self._user_recent = user_recent or {}
        self.user_top_calls: list[tuple[str, str]] = []

    async def get_similar_artists(self, artist: str, limit: int = 25) -> list[SimilarArtist]:
        return self._similar.get(artist, [])[:limit]

    async def get_artist_info(self, artist: str) -> ArtistInfo:
        if artist not in self._info:
            raise NotFoundError(f"Unknown artist: {artist}")
        return self._info[artist]

    async def get_top_tracks(self, artist: str, limit: int = 10) -> list[TrackInfo]:
        return self._tracks.get(artist, [])[:limit]

    async def get_user_top_artists(
        self, username: str, period: str = "3month", limit: int = 50
    ) -> list[str]:
        self.user_top_calls.append((username, period))
        return self._user_top.get((username, period), [])[:limit]

    async def get_user_recent_tracks(
        self, username: str, limit: int = 20
    ) -> list[RecentTrack]:
        return self._user_recent.get(username, [])[:limit]


def _make_fake_client(
    user_top: dict[tuple[str, str], list[str]] | None = None,
    user_recent: dict[str, list[RecentTrack]] | None = None,
) -> FakeMusicClient:
    return FakeMusicClient(
        similar={
            "Radiohead": [SimilarArtist("Thom Yorke", 0.9), SimilarArtist("Portishead", 0.8)],
            "Thom Yorke": [
                SimilarArtist("Radiohead", 0.95),  # excluded (seed)
                SimilarArtist("Thom Yorke", 1.0),  # excluded (hop1)
                SimilarArtist("Moderat", 0.7),
            ],
            "Portishead": [
                SimilarArtist("Radiohead", 0.8),
                SimilarArtist("Massive Attack", 0.9),
            ],
        },
        info={
            "Moderat": ArtistInfo(
                name="Moderat",
                bio="Berlin electronic trio.",
                tags=["electronic", "minimal", "german"],
                url="https://last.fm/music/Moderat",
            ),
            "Massive Attack": ArtistInfo(
                name="Massive Attack",
                bio="Bristol trip-hop pioneers.",
                tags=["trip-hop", "electronic", "downtempo"],
                url="https://last.fm/music/Massive+Attack",
            ),
        },
        tracks={
            "Moderat": [TrackInfo("Bad Kingdom", "https://last.fm/music/Moderat/_/Bad+Kingdom")],
            "Massive Attack": [
                TrackInfo("Teardrop", "https://last.fm/music/Massive+Attack/_/Teardrop")
            ],
        },
        user_top=user_top,
        user_recent=user_recent,
    )


def test_service_two_hop_avoids_backtracking() -> None:
    service = MusicRecommendationService(client=_make_fake_client(), rng=random.Random(42))
    rec = asyncio.run(service.recommend("Radiohead", include_trace=True))

    assert rec.artist in {"Moderat", "Massive Attack"}
    assert rec.track is not None
    assert rec.trace is not None
    assert len(rec.trace) == 3
    assert rec.trace[0] == "Radiohead"
    assert rec.trace[2] == rec.artist
    assert rec.trace[1] != rec.artist


def test_service_respects_min_match_floor() -> None:
    client = FakeMusicClient(
        similar={
            "Radiohead": [
                SimilarArtist("Frank Sinatra", 0.05),
                SimilarArtist("Portishead", 0.85),
            ],
            "Portishead": [
                SimilarArtist("Frank Sinatra", 0.02),
                SimilarArtist("Massive Attack", 0.9),
            ],
        },
        info={
            "Massive Attack": ArtistInfo("Massive Attack", "Trip-hop.", ["trip-hop"]),
            "Frank Sinatra": ArtistInfo("Frank Sinatra", "Crooner.", ["jazz"]),
        },
        tracks={"Massive Attack": [TrackInfo("Teardrop")]},
    )
    service = MusicRecommendationService(client=client, rng=random.Random(0))
    for _ in range(10):
        rec = asyncio.run(service.recommend("Radiohead", min_match=0.25))
        assert rec.artist == "Massive Attack"


def test_service_retries_dead_end_hop1() -> None:
    client = FakeMusicClient(
        similar={
            "Seed": [SimilarArtist("DeadEnd", 0.9), SimilarArtist("Alive", 0.8)],
            "DeadEnd": [SimilarArtist("Seed", 0.9)],  # only points back to seed
            "Alive": [SimilarArtist("Target", 0.7)],
        },
        info={"Target": ArtistInfo("Target", "Cool band.", ["rock"])},
        tracks={"Target": [TrackInfo("Hit Song")]},
    )
    service = MusicRecommendationService(client=client, rng=random.Random(1))
    rec = asyncio.run(service.recommend("Seed", include_trace=True))

    assert rec.artist == "Target"
    assert rec.trace == ["Seed", "Alive", "Target"]


def test_service_raises_not_found_when_no_similar_artists() -> None:
    client = FakeMusicClient(similar={}, info={}, tracks={})
    service = MusicRecommendationService(client=client)

    with pytest.raises(NotFoundError):
        asyncio.run(service.recommend("Nobody"))


def test_daily_falls_back_to_overall_and_excludes_known_artists() -> None:
    client = _make_fake_client(
        user_top={
            ("alice", "3month"): [],
            ("alice", "overall"): ["Radiohead", "Moderat"],  # Moderat is already known
        }
    )
    service = MusicRecommendationService(client=client, rng=random.Random(3))
    rec = asyncio.run(
        service.recommend_daily("alice", include_trace=True, today=date(2026, 11, 29))
    )

    assert ("alice", "3month") in client.user_top_calls
    assert ("alice", "overall") in client.user_top_calls
    assert rec.artist == "Massive Attack"  # Moderat excluded because user already listens to it
    assert rec.recommended_date == date(2026, 11, 29)
    assert rec.trace == ["Radiohead", "Portishead", "Massive Attack"]


def test_daily_caches_per_date_and_supports_refresh() -> None:
    client = _make_fake_client(user_top={("alice", "3month"): ["Radiohead"]})
    service = MusicRecommendationService(client=client, rng=random.Random(10))
    day1 = date(2026, 11, 29)
    day2 = date(2026, 11, 30)

    first = asyncio.run(service.recommend_daily("alice", include_trace=False, today=day1))
    second = asyncio.run(service.recommend_daily("alice", include_trace=True, today=day1))
    assert first.artist == second.artist
    assert first.trace is None
    assert second.trace is not None
    assert len(client.user_top_calls) == 1  # served from cache on second call

    asyncio.run(service.recommend_daily("alice", refresh=True, today=day1))
    assert len(client.user_top_calls) == 2

    next_day = asyncio.run(service.recommend_daily("alice", today=day2))
    assert next_day.recommended_date == day2
    assert len(client.user_top_calls) == 3


def test_daily_missing_username_raises_domain_error() -> None:
    service = MusicRecommendationService(client=_make_fake_client())
    with pytest.raises(DomainError, match="LASTFM_USERNAME"):
        asyncio.run(service.recommend_daily(""))


def test_clean_lastfm_bio_strips_read_more_and_html() -> None:
    raw = (
        "Radiohead are an English rock band &amp; stuff. "
        '<a href="https://www.last.fm/music/Radiohead">Read more on Last.fm</a>'
    )
    assert clean_lastfm_bio(raw) == "Radiohead are an English rock band & stuff."


def test_lastfm_client_maps_error_6_to_not_found() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": 6, "message": "The artist could not be found"})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LastFmClient(api_key="test-key", http_client=http)
            with pytest.raises(NotFoundError, match="could not be found"):
                await client.get_similar_artists("NonExistentBand")

    asyncio.run(run())


def test_lastfm_client_get_user_top_artists() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["method"] == "user.gettopartists"
        assert request.url.params["user"] == "alice"
        assert request.url.params["period"] == "3month"
        return httpx.Response(
            200,
            json={"topartists": {"artist": [{"name": "Radiohead"}, {"name": "Boards of Canada"}]}},
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LastFmClient(api_key="test-key", http_client=http)
            artists = await client.get_user_top_artists("alice")
            assert artists == ["Radiohead", "Boards of Canada"]

    asyncio.run(run())


def test_lastfm_client_missing_key_raises_upstream_error() -> None:
    async def run() -> None:
        async with httpx.AsyncClient() as http:
            client = LastFmClient(api_key="", http_client=http)
            with pytest.raises(UpstreamError, match="LASTFM_API_KEY"):
                await client.get_similar_artists("Radiohead")

    asyncio.run(run())


def test_recommendations_endpoint_with_and_without_trace() -> None:
    app = create_app()
    fake_service = MusicRecommendationService(client=_make_fake_client(), rng=random.Random(7))
    app.dependency_overrides[get_music_service] = lambda: fake_service

    client = TestClient(app)

    resp_default = client.get("/api/v1/music/recommendations", params={"artist": "Radiohead"})
    assert resp_default.status_code == 200
    body_default = resp_default.json()
    assert body_default["artist"] in {"Moderat", "Massive Attack"}
    assert "trace" not in body_default
    assert body_default["track"]["name"] in {"Bad Kingdom", "Teardrop"}
    assert len(body_default["tags"]) > 0

    resp_trace = client.get(
        "/api/v1/music/recommendations",
        params={"artist": "Radiohead", "include_trace": "true"},
    )
    assert resp_trace.status_code == 200
    body_trace = resp_trace.json()
    assert len(body_trace["trace"]) == 3
    assert body_trace["trace"][0] == "Radiohead"


def test_daily_endpoint() -> None:
    app = create_app()
    fake_client = _make_fake_client(user_top={("alice", "3month"): ["Radiohead"]})
    fake_service = MusicRecommendationService(client=fake_client, rng=random.Random(7))
    app.dependency_overrides[get_music_service] = lambda: fake_service
    app.dependency_overrides[get_settings] = lambda: Settings(lastfm_username="alice")

    client = TestClient(app)

    resp1 = client.get("/api/v1/music/daily")
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["artist"] in {"Moderat", "Massive Attack"}
    assert body1["date"] == date.today().isoformat()
    assert "trace" not in body1

    resp2 = client.get("/api/v1/music/daily", params={"include_trace": "true"})
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["artist"] == body1["artist"]
    assert len(body2["trace"]) == 3


def test_lastfm_client_get_user_recent_tracks() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["method"] == "user.getrecenttracks"
        assert request.url.params["user"] == "Xero21"
        assert request.url.params["limit"] == "2"
        return httpx.Response(
            200,
            json={
                "recenttracks": {
                    "track": [
                        {
                            "artist": {"#text": "Radiohead"},
                            "name": "Weird Fishes/Arpeggi",
                            "album": {"#text": "In Rainbows"},
                            "url": "https://www.last.fm/music/Radiohead/_/Weird+Fishes",
                            "@attr": {"nowplaying": "true"},
                        },
                        {
                            "artist": {"#text": "Portishead"},
                            "name": "Glory Box",
                            "album": {"#text": ""},
                            "url": "https://www.last.fm/music/Portishead/_/Glory+Box",
                            "date": {"uts": "1734880000", "#text": "22 Dec 2024, 15:06"},
                        },
                        {
                            "artist": {"#text": "Extra"},
                            "name": "Should Be Sliced",
                            "date": {"uts": "1734879000"},
                        },
                    ]
                }
            },
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LastFmClient(api_key="test-key", http_client=http)
            tracks = await client.get_user_recent_tracks("Xero21", limit=2)
            assert len(tracks) == 2
            assert tracks[0] == RecentTrack(
                artist="Radiohead",
                track="Weird Fishes/Arpeggi",
                album="In Rainbows",
                url="https://www.last.fm/music/Radiohead/_/Weird+Fishes",
                played_at=None,
                now_playing=True,
            )
            assert tracks[1] == RecentTrack(
                artist="Portishead",
                track="Glory Box",
                album=None,
                url="https://www.last.fm/music/Portishead/_/Glory+Box",
                played_at=datetime.fromtimestamp(1734880000, tz=UTC),
                now_playing=False,
            )

    asyncio.run(run())


def test_lastfm_recent_tracks_blank_username_raises_domain_error() -> None:
    service = MusicRecommendationService(client=_make_fake_client())
    with pytest.raises(DomainError, match="Username"):
        asyncio.run(service.get_user_recent_tracks("   "))


def test_lastfm_user_recent_endpoint() -> None:
    app = create_app()
    played = datetime(2026, 12, 22, 12, 0, 0, tzinfo=UTC)
    fake_client = _make_fake_client(
        user_recent={
            "Xero21": [
                RecentTrack(
                    artist="Deftones",
                    track="Digital Bath",
                    album="White Pony",
                    url="https://www.last.fm/music/Deftones/_/Digital+Bath",
                    played_at=None,
                    now_playing=True,
                ),
                RecentTrack(
                    artist="Tool",
                    track="Schism",
                    album="Lateralus",
                    played_at=played,
                    now_playing=False,
                ),
            ]
        }
    )
    fake_service = MusicRecommendationService(client=fake_client)
    app.dependency_overrides[get_music_service] = lambda: fake_service

    client = TestClient(app)

    resp = client.get("/api/v1/music/lastfm/users/Xero21/recent", params={"limit": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) == 2
    assert body[0] == {
        "artist": "Deftones",
        "track": "Digital Bath",
        "album": "White Pony",
        "url": "https://www.last.fm/music/Deftones/_/Digital+Bath",
        "now_playing": True,
    }
    assert body[1] == {
        "artist": "Tool",
        "track": "Schism",
        "album": "Lateralus",
        "played_at": played.isoformat(),
        "now_playing": False,
    }


def test_lastfm_client_403_error_17_maps_to_private_domain_error() -> None:
    secret_key = "super-secret-lastfm-key"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={"error": 17, "message": "Login: User required to be logged in"},
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LastFmClient(api_key=secret_key, http_client=http)
            with pytest.raises(DomainError, match="private") as exc_info:
                await client.get_user_recent_tracks("PrivateUser")
            assert secret_key not in str(exc_info.value)

    asyncio.run(run())


def test_lastfm_client_http_error_does_not_leak_api_key() -> None:
    secret_key = "super-secret-lastfm-key"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LastFmClient(api_key=secret_key, http_client=http)
            with pytest.raises(UpstreamError, match="HTTP 503") as exc_info:
                await client.get_user_recent_tracks("Xero21")
            assert secret_key not in str(exc_info.value)

    asyncio.run(run())
