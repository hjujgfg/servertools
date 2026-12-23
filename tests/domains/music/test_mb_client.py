import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from servertools.core.exceptions import UpstreamError
from servertools.domains.music.mb_client import (
    AsyncRateLimiter,
    ListenBrainzClient,
    MusicBrainzClient,
)
from servertools.domains.music.mix_repository import SqliteMusicMixRepository


def test_sqlite_entity_cache_ttl_and_negative_caching(tmp_path: Path) -> None:
    repo = SqliteMusicMixRepository(tmp_path / "music.db")
    t0 = datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC)

    repo.set_cached("mb:artist_search", "radiohead", {"id": "mbid-1"}, ttl_seconds=60, now=t0)
    hit = repo.get_cached("mb:artist_search", "radiohead", now=t0 + timedelta(seconds=30))
    assert hit is not None
    assert hit.payload == {"id": "mbid-1"}

    # Expired after TTL
    expired = repo.get_cached("mb:artist_search", "radiohead", now=t0 + timedelta(seconds=61))
    assert expired is None

    # Negative cache stores JSON null distinctly from cache miss
    repo.set_cached("mb:artist_search", "ghost", None, ttl_seconds=60, now=t0)
    neg_hit = repo.get_cached("mb:artist_search", "ghost", now=t0 + timedelta(seconds=10))
    assert neg_hit is not None
    assert neg_hit.payload is None

    assert repo.delete_cached("mb:artist_search", "ghost") is True
    assert repo.get_cached("mb:artist_search", "ghost", now=t0 + timedelta(seconds=10)) is None


def test_sqlite_verdicts_upsert_and_lookup_by_mbid(tmp_path: Path) -> None:
    repo = SqliteMusicMixRepository(tmp_path / "music.db")
    rec = repo.upsert_verdict(
        artist_name="  The   Prodigy ",
        mbid="4a4ee089-93b1-4470-af9a-6ff575d32704",
        verdict="human",
        confidence=0.95,
        source="provenance_rules",
        signals={"earliest_known_year": 1990},
        reason="Pre-2023 history",
    )
    assert rec.artist_key == "the prodigy"
    assert rec.artist_name == "The   Prodigy"

    by_name = repo.get_verdict("THE PRODIGY")
    assert by_name is not None
    assert by_name.mbid == "4a4ee089-93b1-4470-af9a-6ff575d32704"

    by_mbid = repo.get_verdict_by_mbid("4a4ee089-93b1-4470-af9a-6ff575d32704")
    assert by_mbid is not None
    assert by_mbid.verdict == "human"

    # Manual override without mbid keeps previously stored mbid via COALESCE
    updated = repo.upsert_verdict(
        artist_name="The Prodigy",
        verdict="human",
        confidence=1.0,
        source="manual",
        signals={"manual_override": True},
        reason="Confirmed manually",
    )
    assert updated.mbid == "4a4ee089-93b1-4470-af9a-6ff575d32704"
    assert updated.source == "manual"
    assert len(repo.list_verdicts(verdict="human")) == 1
    assert repo.list_verdicts(verdict="ai_slop") == []


def test_musicbrainz_find_artist_prefers_exact_match_and_caches(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.headers["User-Agent"] == "servertools-test/1.0"
        assert request.url.params["fmt"] == "json"
        return httpx.Response(
            200,
            json={
                "artists": [
                    {"id": "partial-id", "name": "Portishead Tribute", "score": 98},
                    {
                        "id": "real-id",
                        "name": "Portishead",
                        "score": 95,
                        "type": "Group",
                        "country": "GB",
                        "life-span": {"begin": "1991"},
                        "tags": [{"name": "trip hop", "count": 10}],
                    },
                ]
            },
        )

    async def run() -> None:
        repo = SqliteMusicMixRepository(tmp_path / "mb.db")
        limiter = AsyncRateLimiter(min_interval_seconds=0.0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = MusicBrainzClient(
                http_client=http,
                user_agent="servertools-test/1.0",
                cache=repo,
                rate_limiter=limiter,
            )
            hit1 = await client.find_artist("Portishead")
            hit2 = await client.find_artist("  portishead ")
            assert hit1 is not None
            assert hit1.mbid == "real-id"
            assert hit1.begin_year == 1991
            assert hit2 == hit1
            assert calls == 1  # second call served from SQLite cache

    asyncio.run(run())


def test_musicbrainz_find_artist_rejects_low_score_mismatch(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "artists": [
                    {"id": "unrelated-id", "name": "Midnight Breeze", "score": 65},
                ]
            },
        )

    async def run() -> None:
        repo = SqliteMusicMixRepository(tmp_path / "mb_miss.db")
        limiter = AsyncRateLimiter(min_interval_seconds=0.0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = MusicBrainzClient(
                http_client=http,
                user_agent="servertools-test/1.0",
                cache=repo,
                rate_limiter=limiter,
            )
            assert await client.find_artist("Midnight LoFi Study Beats AI") is None
            assert await client.find_artist("Midnight LoFi Study Beats AI") is None
            assert calls == 1  # negative miss cached

    asyncio.run(run())


def test_musicbrainz_get_artist_profile_parses_relations_and_releases(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/artist/mbid-radiohead")
        assert "release-groups" in request.url.params["inc"]
        return httpx.Response(
            200,
            json={
                "id": "mbid-radiohead",
                "name": "Radiohead",
                "type": "Group",
                "country": "GB",
                "life-span": {"begin": "1985"},
                "genres": [{"name": "alternative rock", "count": 40}],
                "tags": [
                    {"name": "art rock", "count": 30},
                    {"name": "alternative rock", "count": 20},
                ],
                "release-groups": [
                    {
                        "id": "rg-1",
                        "title": "OK Computer",
                        "primary-type": "Album",
                        "first-release-date": "1997-05-21",
                    },
                    {
                        "id": "rg-2",
                        "title": "Pablo Honey",
                        "primary-type": "Album",
                        "first-release-date": "1993-02-22",
                    },
                ],
                "relations": [
                    {
                        "target-type": "artist",
                        "type": "member of band",
                        "direction": "backward",
                        "artist": {"id": "mbid-thom", "name": "Thom Yorke"},
                    },
                    {
                        "target-type": "label",
                        "type": "recording contract",
                        "label": {"id": "lbl-xl", "name": "XL Recordings"},
                    },
                    {
                        "target-type": "url",
                        "type": "bandcamp",
                        "url": {"resource": "https://radiohead.bandcamp.com"},
                    },
                    {
                        "target-type": "url",
                        "type": "discogs",
                        "url": {"resource": "https://www.discogs.com/artist/3840"},
                    },
                ],
            },
        )

    async def run() -> None:
        repo = SqliteMusicMixRepository(tmp_path / "mb_prof.db")
        limiter = AsyncRateLimiter(min_interval_seconds=0.0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = MusicBrainzClient(
                http_client=http,
                user_agent="servertools-test/1.0",
                cache=repo,
                rate_limiter=limiter,
            )
            profile = await client.get_artist_profile("mbid-radiohead")
            assert profile is not None
            assert profile.earliest_release_year == 1993
            assert profile.earliest_known_year == 1985
            assert profile.tags[:2] == ("alternative rock", "art rock")
            assert profile.labels == ("XL Recordings",)
            assert len(profile.member_or_related_artists) == 1
            assert profile.member_or_related_artists[0].target_name == "Thom Yorke"
            assert len(profile.provenance_urls) == 2

    asyncio.run(run())


def test_musicbrainz_retries_once_on_503(tmp_path: Path) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"artists": []})

    async def run() -> None:
        limiter = AsyncRateLimiter(min_interval_seconds=0.0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = MusicBrainzClient(
                http_client=http,
                user_agent="servertools-test/1.0",
                rate_limiter=limiter,
            )
            assert await client.find_artist("Nobody") is None
            assert attempts == 2

    asyncio.run(run())


def test_musicbrainz_search_artists_by_tags(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params["query"]
        assert 'tag:"dub techno"' in q
        assert 'tag:"shoegaze"' in q
        assert "country:DE" in q
        assert "begin:[1990 TO 2005]" in q
        return httpx.Response(
            200,
            json={
                "artists": [
                    {
                        "id": "mbid-bc",
                        "name": "Basic Channel",
                        "score": 100,
                        "country": "DE",
                        "life-span": {"begin": "1993"},
                    }
                ]
            },
        )

    async def run() -> None:
        repo = SqliteMusicMixRepository(tmp_path / "mb_tags.db")
        limiter = AsyncRateLimiter(min_interval_seconds=0.0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = MusicBrainzClient(
                http_client=http,
                user_agent="servertools-test/1.0",
                cache=repo,
                rate_limiter=limiter,
            )
            hits = await client.search_artists_by_tags(
                ["Shoegaze", "dub techno"],
                country="de",
                begin_year_from=1990,
                begin_year_to=2005,
                limit=10,
            )
            assert len(hits) == 1
            assert hits[0].name == "Basic Channel"

    asyncio.run(run())


def test_listenbrainz_top_recordings_omits_query_params_and_deduplicates(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path == "/1/popularity/top-recordings-for-artist/mbid-1"
        assert dict(request.url.params) == {}  # critical: no ?count= param without token
        return httpx.Response(
            200,
            json=[
                {
                    "recording_mbid": "rec-1",
                    "recording_name": "Teardrop",
                    "artist_name": "Massive Attack",
                    "release_name": "Mezzanine",
                    "total_listen_count": 12000,
                    "total_user_count": 900,
                },
                {
                    "recording_mbid": "rec-1-dup",
                    "recording_name": "teardrop",
                    "artist_name": "Massive Attack",
                    "total_listen_count": 500,
                    "total_user_count": 100,
                },
                {
                    "recording_mbid": "rec-2",
                    "recording_name": "Angel",
                    "artists": [{"artist_credit_name": "Massive Attack"}],
                    "total_listen_count": 9000,
                    "total_user_count": 700,
                },
            ],
        )

    async def run() -> None:
        repo = SqliteMusicMixRepository(tmp_path / "lb.db")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = ListenBrainzClient(
                http_client=http,
                user_agent="servertools-test/1.0",
                cache=repo,
            )
            recs1 = await client.get_top_recordings_for_artist("mbid-1", limit=10)
            recs2 = await client.get_top_recordings_for_artist("mbid-1", limit=1)
            assert [r.recording_name for r in recs1] == ["Teardrop", "Angel"]
            assert recs1[1].artist_name == "Massive Attack"
            assert [r.recording_name for r in recs2] == ["Teardrop"]
            assert calls == 1

    asyncio.run(run())


def test_listenbrainz_top_recordings_401_returns_empty() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Auth required"})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = ListenBrainzClient(http_client=http, user_agent="servertools-test/1.0")
            assert await client.get_top_recordings_for_artist("mbid-1") == []

    asyncio.run(run())


def test_listenbrainz_lookup_and_similarity(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/1/metadata/lookup/":
            return httpx.Response(
                200,
                json={
                    "artist_mbids": ["mbid-seed"],
                    "artist_credit_name": "Portishead",
                    "recording_mbid": "rec-roads",
                    "recording_name": "Roads",
                },
            )
        if request.url.path == "/similar-artists/json":
            return httpx.Response(
                200,
                json=[
                    {"artist_mbid": "mbid-seed", "name": "Portishead", "score": None},
                    {"artist_mbid": "mbid-ma", "name": "Massive Attack", "score": 5769},
                ],
            )
        if request.url.path == "/similar-recordings/json":
            return httpx.Response(
                200,
                json=[
                    {"recording_mbid": "rec-roads", "recording_name": "Roads", "score": None},
                    {
                        "recording_mbid": "rec-teardrop",
                        "recording_name": "Teardrop",
                        "artist_mbids": ["mbid-ma"],
                        "artist_credit_name": "Massive Attack",
                        "score": 812,
                    },
                ],
            )
        return httpx.Response(500)

    async def run() -> None:
        repo = SqliteMusicMixRepository(tmp_path / "lb_sim.db")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = ListenBrainzClient(
                http_client=http,
                user_agent="servertools-test/1.0",
                cache=repo,
            )
            lookup = await client.lookup_recording("Portishead", "Roads")
            assert lookup is not None
            assert lookup.artist_mbids == ("mbid-seed",)
            assert lookup.recording_mbid == "rec-roads"

            sim_artists = await client.get_similar_artists("mbid-seed")
            assert len(sim_artists) == 1
            assert sim_artists[0].name == "Massive Attack"
            assert sim_artists[0].score == 5769.0

            sim_recs = await client.get_similar_recordings("rec-roads")
            assert len(sim_recs) == 1
            assert sim_recs[0].recording_name == "Teardrop"

    asyncio.run(run())


def test_listenbrainz_500_raises_upstream_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Bad Gateway")

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = ListenBrainzClient(http_client=http, user_agent="servertools-test/1.0")
            with pytest.raises(UpstreamError, match="HTTP 502"):
                await client.lookup_recording("Portishead", "Roads")

    asyncio.run(run())
