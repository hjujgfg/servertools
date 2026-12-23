import asyncio
import json
import random
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from servertools.core.exceptions import UpstreamError
from servertools.domains.music.mb_client import (
    ArtistProfile,
    ArtistRelation,
    ArtistSearchHit,
    RecordingLookupResult,
    SimilarArtistResult,
    SimilarRecordingResult,
    TopRecordingResult,
)
from servertools.domains.music.mix_repository import SqliteMusicMixRepository
from servertools.domains.music.mix_service import (
    DailyMixService,
    compute_bucket_quotas,
    popularity_damped_score,
)
from servertools.domains.music.repository import (
    SqliteScrobbleRepository,
    SqliteTrackTagRepository,
)
from servertools.domains.music.router import get_mix_service
from servertools.domains.music.verifier import ArtistVerificationService
from servertools.main import create_app


class FakeKnowledgeClient:
    def __init__(
        self,
        profiles: dict[str, ArtistProfile],
        tag_results: dict[str, list[ArtistSearchHit]] | None = None,
    ) -> None:
        self._profiles = dict(profiles)
        self._by_name = {p.name.casefold(): p for p in profiles.values()}
        self._tag_results = {k.lower(): v for k, v in (tag_results or {}).items()}

    async def find_artist(self, name: str) -> ArtistSearchHit | None:
        prof = self._by_name.get(name.strip().casefold())
        if prof is None:
            return None
        return ArtistSearchHit(
            mbid=prof.mbid,
            name=prof.name,
            score=100,
            artist_type=prof.artist_type,
            country=prof.country,
            begin_year=prof.begin_year,
            tags=prof.tags,
        )

    async def get_artist_profile(self, mbid: str) -> ArtistProfile | None:
        return self._profiles.get(mbid)

    async def search_artists_by_tags(
        self,
        tags: Sequence[str],
        *,
        country: str | None = None,
        begin_year_from: int | None = None,
        begin_year_to: int | None = None,
        limit: int = 25,
    ) -> list[ArtistSearchHit]:
        key = "+".join(sorted(t.strip().lower() for t in tags))
        if key in self._tag_results:
            return list(self._tag_results[key])[:limit]
        for t in tags:
            if t.strip().lower() in self._tag_results:
                return list(self._tag_results[t.strip().lower()])[:limit]
        return []


class FakeListenBrainzClient:
    def __init__(
        self,
        *,
        lookups: dict[tuple[str, str], RecordingLookupResult] | None = None,
        similar_artists: dict[str, list[SimilarArtistResult]] | None = None,
        similar_recordings: dict[str, list[SimilarRecordingResult]] | None = None,
        top_recordings: dict[str, list[TopRecordingResult]] | None = None,
    ) -> None:
        self._lookups = {(a.casefold(), t.casefold()): v for (a, t), v in (lookups or {}).items()}
        self._sim_artists = dict(similar_artists or {})
        self._sim_recs = dict(similar_recordings or {})
        self._top_recs = dict(top_recordings or {})

    async def lookup_recording(
        self, artist_name: str, recording_name: str
    ) -> RecordingLookupResult | None:
        return self._lookups.get((artist_name.casefold(), recording_name.casefold()))

    async def get_top_recordings_for_artist(
        self, artist_mbid: str, *, limit: int = 25
    ) -> list[TopRecordingResult]:
        return self._top_recs.get(artist_mbid, [])[:limit]

    async def get_similar_artists(
        self, artist_mbid: str, *, limit: int = 50
    ) -> list[SimilarArtistResult]:
        return self._sim_artists.get(artist_mbid, [])[:limit]

    async def get_similar_recordings(
        self, recording_mbid: str, *, limit: int = 50
    ) -> list[SimilarRecordingResult]:
        return self._sim_recs.get(recording_mbid, [])[:limit]


class FakeSequencingLLM:
    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail
        self.calls = 0

    async def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
    ) -> str:
        self.calls += 1
        if self._fail:
            raise UpstreamError("DeepInfra unavailable")
        data = json.loads(user)
        if "seed_artists" in data and "tracks" not in data:
            return json.dumps(
                {
                    "bridges": [
                        {"genre": "dub techno", "why": "Shared hypnotic bass texture"},
                        {"genre": "krautrock", "why": "Motorik pulse and analog synths"},
                    ]
                }
            )
        n = len(data["tracks"])
        # Reverse order slightly while keeping first anchor first if present
        indices = list(range(n))
        return json.dumps(
            {
                "ordered_indices": indices,
                "title": "Neon Pulse & Analog Echoes",
                "description": "Anchored in breakbeat favorites, drifting into dub techno.",
            }
        )


def _build_rich_fixture(
    tmp_path: Path, *, llm: FakeSequencingLLM | None = None
) -> tuple[DailyMixService, SqliteScrobbleRepository, SqliteTrackTagRepository, datetime]:
    now = datetime(2026, 12, 23, 18, 0, 0, tzinfo=UTC)
    db_file = tmp_path / "mix.db"
    scrobbles = SqliteScrobbleRepository(db_file)
    tags = SqliteTrackTagRepository(db_file)
    mix_repo = SqliteMusicMixRepository(db_file)

    # Recent scrobbles (seed candidates) + older rediscovered anchors (>30d ago)
    scrobbles.add(
        artist="The Prodigy", track="Invaders Must Die", played_at=now - timedelta(days=1)
    )
    scrobbles.add(artist="The Prodigy", track="Omen", played_at=now - timedelta(days=2))
    scrobbles.add(artist="Portishead", track="Roads", played_at=now - timedelta(days=3))
    scrobbles.add(artist="Radiohead", track="Idioteque", played_at=now - timedelta(days=45))
    scrobbles.add(artist="Massive Attack", track="Teardrop", played_at=now - timedelta(days=50))
    tags.add_tag(artist="The Prodigy", track="Invaders Must Die", tag="liked")
    tags.add_tag(artist="Radiohead", track="Idioteque", tag="loved")
    tags.add_tag(artist="Massive Attack", track="Teardrop", tag="liked")

    profiles = {
        "mb-prodigy": ArtistProfile(
            mbid="mb-prodigy",
            name="The Prodigy",
            country="GB",
            begin_year=1990,
            tags=("big beat", "electronic", "breakbeat"),
            member_or_related_artists=(
                ArtistRelation("member of band", "mb-liam", "Liam Howlett"),
            ),
        ),
        "mb-portishead": ArtistProfile(
            mbid="mb-portishead",
            name="Portishead",
            country="GB",
            begin_year=1991,
            tags=("trip hop", "electronic"),
        ),
        "mb-chems": ArtistProfile(
            mbid="mb-chems",
            name="The Chemical Brothers",
            country="GB",
            begin_year=1989,
            tags=("big beat", "electronic"),
        ),
        "mb-underworld": ArtistProfile(
            mbid="mb-underworld",
            name="Underworld",
            country="GB",
            begin_year=1987,
            tags=("electronic", "techno"),
        ),
        "mb-orbital": ArtistProfile(
            mbid="mb-orbital",
            name="Orbital",
            country="GB",
            begin_year=1989,
            tags=("electronic", "techno"),
        ),
        "mb-leftfield": ArtistProfile(
            mbid="mb-leftfield",
            name="Leftfield",
            country="GB",
            begin_year=1989,
            tags=("electronic", "house"),
        ),
        "mb-slop": ArtistProfile(
            mbid="mb-slop",
            name="Velvet AI Beats",
            begin_year=2025,
            tags=("suno", "electronic"),
        ),
        "mb-liam": ArtistProfile(
            mbid="mb-liam",
            name="Liam Howlett",
            country="GB",
            begin_year=1988,
            tags=("breakbeat", "electronic"),
        ),
        "mb-autechre": ArtistProfile(
            mbid="mb-autechre",
            name="Autechre",
            country="GB",
            begin_year=1987,
            tags=("idm", "electronic"),
        ),
        "mb-plaid": ArtistProfile(
            mbid="mb-plaid",
            name="Plaid",
            country="GB",
            begin_year=1989,
            tags=("idm", "electronic"),
        ),
        "mb-basic": ArtistProfile(
            mbid="mb-basic",
            name="Basic Channel",
            country="DE",
            begin_year=1993,
            tags=("dub techno", "techno"),
        ),
        "mb-can": ArtistProfile(
            mbid="mb-can",
            name="Can",
            country="DE",
            begin_year=1968,
            tags=("krautrock", "experimental"),
        ),
        "mb-kraftwerk": ArtistProfile(
            mbid="mb-kraftwerk",
            name="Kraftwerk",
            country="DE",
            begin_year=1970,
            tags=("electronic", "krautrock"),
        ),
        "mb-tricky": ArtistProfile(
            mbid="mb-tricky",
            name="Tricky",
            country="GB",
            begin_year=1994,
            tags=("trip hop", "big beat"),
        ),
    }

    mb = FakeKnowledgeClient(
        profiles=profiles,
        tag_results={
            "dub techno": [
                ArtistSearchHit(mbid="mb-slop", name="Velvet AI Beats", score=100),
                ArtistSearchHit(mbid="mb-basic", name="Basic Channel", score=100),
            ],
            "krautrock": [ArtistSearchHit(mbid="mb-can", name="Can", score=100)],
            "big beat+electronic": [ArtistSearchHit(mbid="mb-tricky", name="Tricky", score=100)],
            "big beat": [ArtistSearchHit(mbid="mb-kraftwerk", name="Kraftwerk", score=100)],
            "electronic": [ArtistSearchHit(mbid="mb-kraftwerk", name="Kraftwerk", score=100)],
        },
    )

    lb = FakeListenBrainzClient(
        lookups={
            ("The Prodigy", "Invaders Must Die"): RecordingLookupResult(
                artist_mbids=("mb-prodigy",),
                artist_credit_name="The Prodigy",
                recording_mbid="rec-invaders",
                recording_name="Invaders Must Die",
            ),
            ("Portishead", "Roads"): RecordingLookupResult(
                artist_mbids=("mb-portishead",),
                artist_credit_name="Portishead",
                recording_mbid="rec-roads",
                recording_name="Roads",
            ),
        },
        similar_recordings={
            "rec-invaders": [
                SimilarRecordingResult(
                    recording_mbid="rec-slop-1",
                    recording_name="Fake AI Track",
                    artist_mbids=("mb-slop",),
                    artist_name="Velvet AI Beats",
                    score=9999.0,
                ),
                SimilarRecordingResult(
                    recording_mbid="rec-block-rockin",
                    recording_name="Block Rockin' Beats",
                    artist_mbids=("mb-chems",),
                    artist_name="The Chemical Brothers",
                    score=800.0,
                ),
            ]
        },
        similar_artists={
            "mb-prodigy": [
                SimilarArtistResult("mb-slop", "Velvet AI Beats", 9999.0),
                SimilarArtistResult("mb-chems", "The Chemical Brothers", 5000.0),
                SimilarArtistResult("mb-underworld", "Underworld", 4200.0),
                SimilarArtistResult("mb-orbital", "Orbital", 3800.0),
                SimilarArtistResult("mb-leftfield", "Leftfield", 3500.0),
            ],
            "mb-underworld": [
                SimilarArtistResult("mb-prodigy", "The Prodigy", 4000.0),
                SimilarArtistResult("mb-autechre", "Autechre", 2100.0),
                SimilarArtistResult("mb-plaid", "Plaid", 1800.0),
            ],
            "mb-orbital": [
                SimilarArtistResult("mb-autechre", "Autechre", 2300.0),
                SimilarArtistResult("mb-plaid", "Plaid", 1900.0),
            ],
        },
        top_recordings={
            "mb-prodigy": [
                TopRecordingResult("rec-p1", "Breathe", "The Prodigy", None, 50000, 4000),
            ],
            "mb-portishead": [
                TopRecordingResult("rec-ph1", "Glory Box", "Portishead", None, 45000, 3500),
            ],
            "mb-chems": [
                TopRecordingResult(
                    "rec-c1", "Star Guitar", "The Chemical Brothers", None, 30000, 2000
                ),
            ],
            "mb-underworld": [
                TopRecordingResult("rec-u1", "Born Slippy", "Underworld", None, 25000, 1800),
            ],
            "mb-orbital": [
                TopRecordingResult("rec-o1", "Halcyon and On and On", "Orbital", None, 12000, 900),
            ],
            "mb-leftfield": [
                TopRecordingResult("rec-l1", "Phat Planet", "Leftfield", None, 8000, 600),
            ],
            "mb-liam": [
                TopRecordingResult("rec-lh1", "Dirtchamber Intro", "Liam Howlett", None, 2000, 150),
            ],
            "mb-autechre": [
                TopRecordingResult("rec-a1", "Bike", "Autechre", None, 9000, 700),
            ],
            "mb-plaid": [
                TopRecordingResult("rec-pl1", "Eyen", "Plaid", None, 4000, 350),
            ],
            "mb-basic": [
                TopRecordingResult("rec-bc1", "Phylyps Trak", "Basic Channel", None, 6000, 500),
            ],
            "mb-can": [
                TopRecordingResult("rec-can1", "Vitamin C", "Can", None, 15000, 1200),
            ],
            "mb-kraftwerk": [
                TopRecordingResult("rec-kw1", "Autobahn", "Kraftwerk", None, 22000, 1900),
            ],
            "mb-tricky": [
                TopRecordingResult("rec-tr1", "Black Steel", "Tricky", None, 11000, 850),
            ],
        },
    )

    verifier = ArtistVerificationService(
        mb_client=mb,
        lb_client=lb,
        repository=mix_repo,
        llm_client=None,
    )
    service = DailyMixService(
        scrobble_repo=scrobbles,
        tag_repo=tags,
        mix_repo=mix_repo,
        verdict_repo=mix_repo,
        mb_client=mb,
        lb_client=lb,
        verifier=verifier,
        llm_client=llm,
        rng=random.Random(42),
        clock=lambda: now,
    )
    return service, scrobbles, tags, now


def test_compute_bucket_quotas_scales_with_adventurousness() -> None:
    weights = {"anchor": 0.20, "close_orbit": 0.35, "outer_orbit": 0.25, "bridge_wildcard": 0.20}
    default_q = compute_bucket_quotas(16, weights, 0.5)
    safe_q = compute_bucket_quotas(16, weights, 0.0)
    wild_q = compute_bucket_quotas(16, weights, 1.0)

    assert sum(default_q.values()) == 16
    assert sum(safe_q.values()) == 16
    assert sum(wild_q.values()) == 16
    assert safe_q["anchor"] > wild_q["anchor"]
    assert wild_q["bridge_wildcard"] > safe_q["bridge_wildcard"]


def test_popularity_damped_score_suppresses_mega_hubs() -> None:
    mega_hub = popularity_damped_score(5000.0, 15_000_000)
    mid_tier = popularity_damped_score(800.0, 40_000)
    niche_gem = popularity_damped_score(150.0, 2_000)
    assert mid_tier > mega_hub
    assert niche_gem > mega_hub


def test_pick_unplayed_track_skips_radio_hit_and_novelty_tracks(tmp_path: Path) -> None:
    service, _, _, _ = _build_rich_fixture(tmp_path)
    recs = [
        TopRecordingResult("r0", "Overplayed #1 Single", "Big Band", None, 900_000, 50_000),
        TopRecordingResult("r-live", "Big Song (Live)", "Big Band", None, 400_000, 20_000),
        TopRecordingResult("r-silence", "4′33″ (Studio mix)", "Big Band", None, 300_000, 15_000),
        *[
            TopRecordingResult(f"r{i}", f"Deep Cut {i}", "Big Band", None, 50_000, 1_000)
            for i in range(1, 10)
        ],
    ]
    picked_titles = {
        service._pick_unplayed_track(
            artist="Big Band",
            mbid="mb-big",
            top_recs=recs,
            can_use_track=lambda _a, _t: True,
        )[0]
        for _ in range(25)
    }
    assert "Overplayed #1 Single" not in picked_titles
    assert "Big Song (Live)" not in picked_titles
    assert "4′33″ (Studio mix)" not in picked_titles
    assert picked_titles.issubset({f"Deep Cut {i}" for i in range(1, 10)})


def test_generate_daily_mix_fills_four_buckets_filters_ai_and_persists(tmp_path: Path) -> None:
    llm = FakeSequencingLLM()
    service, _, _, _ = _build_rich_fixture(tmp_path, llm=llm)

    mix = asyncio.run(service.generate_mix(size=10))
    assert mix.id > 0
    assert mix.profile_slug == "daily"
    assert mix.title == "Neon Pulse & Analog Echoes"
    assert len(mix.items) == 10

    # Max 1 track per artist
    artist_keys = [item.artist.casefold() for item in mix.items]
    assert len(artist_keys) == len(set(artist_keys))

    # AI-slop artist strictly excluded
    assert "velvet ai beats" not in artist_keys

    # All 4 buckets represented
    buckets = {item.bucket for item in mix.items}
    assert buckets == {"anchor", "close_orbit", "outer_orbit", "bridge_wildcard"}

    # Wildcards record bridge strategy & genre
    wildcards = [item for item in mix.items if item.bucket == "bridge_wildcard"]
    assert all(w.bridge_strategy and w.bridge_genre for w in wildcards)

    # Fetch back via get_latest_mix and get_mix
    assert service.get_latest_mix("daily").id == mix.id
    assert service.get_mix(mix.id).title == mix.title


def test_generate_mix_deterministic_fallback_when_llm_fails(tmp_path: Path) -> None:
    llm = FakeSequencingLLM(fail=True)
    service, _, _, _ = _build_rich_fixture(tmp_path, llm=llm)

    mix = asyncio.run(service.generate_mix(size=8))
    assert len(mix.items) == 8
    assert mix.items[0].bucket == "anchor"
    assert "Orbit" in mix.title
    assert "Seeded from" in mix.description


def test_cooldown_prevents_repeating_artists_across_consecutive_mixes(tmp_path: Path) -> None:
    service, _, _, _ = _build_rich_fixture(tmp_path, llm=FakeSequencingLLM())

    mix1 = asyncio.run(service.generate_mix(size=5))
    mix2 = asyncio.run(service.generate_mix(size=5))

    artists1 = {item.artist.casefold() for item in mix1.items}
    artists2 = {item.artist.casefold() for item in mix2.items}
    assert artists1.isdisjoint(artists2)


def test_mix_and_profile_api_endpoints(tmp_path: Path) -> None:
    service, _, _, _ = _build_rich_fixture(tmp_path, llm=FakeSequencingLLM())
    app = create_app()
    app.dependency_overrides[get_mix_service] = lambda: service
    client = TestClient(app)

    # Default daily profile auto-seeded on GET /profiles
    profiles_resp = client.get("/api/v1/music/profiles")
    assert profiles_resp.status_code == 200
    assert any(p["slug"] == "daily" for p in profiles_resp.json())

    # Create a custom mood/context profile via PUT /profiles/{slug}
    put_resp = client.put(
        "/api/v1/music/profiles/focus",
        json={
            "name": "Deep Focus Mix",
            "target_size": 8,
            "adventurousness": 0.4,
            "context_prompt": "deep focus coding, instrumental or minimal vocals",
            "include_tags": ["dub techno"],
            "exclude_tags": ["comedy"],
        },
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["slug"] == "focus"
    assert put_resp.json()["include_tags"] == ["dub techno"]

    # Generate mix with seed_artist override
    gen_resp = client.post(
        "/api/v1/music/mixes/generate",
        params={"seed_artist": "The Prodigy", "size": 8},
    )
    assert gen_resp.status_code == 200
    body = gen_resp.json()
    assert body["seed"]["mode"] == "artist:The Prodigy"
    assert len(body["items"]) == 8
    assert sum(body["bucket_counts"].values()) == 8

    # Retrieve latest & by ID
    latest_resp = client.get("/api/v1/music/mixes/latest", params={"profile": "daily"})
    assert latest_resp.status_code == 200
    assert latest_resp.json()["id"] == body["id"]

    by_id_resp = client.get(f"/api/v1/music/mixes/{body['id']}")
    assert by_id_resp.status_code == 200
    assert by_id_resp.json()["title"] == body["title"]
