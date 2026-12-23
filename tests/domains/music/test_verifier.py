import asyncio
from collections.abc import Sequence
from pathlib import Path

from fastapi.testclient import TestClient

from servertools.core.exceptions import UpstreamError
from servertools.domains.music.mb_client import (
    ArtistProfile,
    ArtistRelation,
    ArtistSearchHit,
    ArtistUrlRelation,
    RecordingLookupResult,
    ReleaseGroupSummary,
    SimilarArtistResult,
    SimilarRecordingResult,
    TopRecordingResult,
)
from servertools.domains.music.mix_repository import SqliteMusicMixRepository
from servertools.domains.music.router import get_verifier_service
from servertools.domains.music.verifier import ArtistVerificationService
from servertools.main import create_app


class FakeKnowledgeClient:
    def __init__(
        self,
        hits: dict[str, ArtistSearchHit] | None = None,
        profiles: dict[str, ArtistProfile] | None = None,
    ) -> None:
        self._hits = {k.casefold(): v for k, v in (hits or {}).items()}
        self._profiles = dict(profiles or {})
        self.find_calls = 0
        self.profile_calls = 0

    async def find_artist(self, name: str) -> ArtistSearchHit | None:
        self.find_calls += 1
        return self._hits.get(name.strip().casefold())

    async def get_artist_profile(self, mbid: str) -> ArtistProfile | None:
        self.profile_calls += 1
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
        return []


class FakeListenBrainzClient:
    def __init__(
        self,
        top_recordings: dict[str, list[TopRecordingResult]] | None = None,
        *,
        fail_popularity: bool = False,
    ) -> None:
        self._top = dict(top_recordings or {})
        self._fail = fail_popularity

    async def lookup_recording(
        self, artist_name: str, recording_name: str
    ) -> RecordingLookupResult | None:
        return None

    async def get_top_recordings_for_artist(
        self, artist_mbid: str, *, limit: int = 25
    ) -> list[TopRecordingResult]:
        if self._fail:
            raise UpstreamError("ListenBrainz down")
        return self._top.get(artist_mbid, [])[:limit]

    async def get_similar_artists(
        self, artist_mbid: str, *, limit: int = 50
    ) -> list[SimilarArtistResult]:
        return []

    async def get_similar_recordings(
        self, recording_mbid: str, *, limit: int = 50
    ) -> list[SimilarRecordingResult]:
        return []


class FakeLLMClient:
    def __init__(self, reply: str | None = None, *, error: Exception | None = None) -> None:
        self._reply = reply
        self._error = error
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
        if self._error is not None:
            raise self._error
        assert self._reply is not None
        return self._reply


def test_pre_2023_artist_passes_instantly_and_caches(tmp_path: Path) -> None:
    mb = FakeKnowledgeClient(
        hits={"The Prodigy": ArtistSearchHit(mbid="mbid-prodigy", name="The Prodigy", score=100)},
        profiles={
            "mbid-prodigy": ArtistProfile(
                mbid="mbid-prodigy",
                name="The Prodigy",
                artist_type="Group",
                country="GB",
                begin_year=1990,
                earliest_release_year=1991,
                tags=("big beat", "electronic"),
            )
        },
    )
    lb = FakeListenBrainzClient()
    llm = FakeLLMClient('{"human_confidence": 0.1, "reason": "should not be called"}')
    repo = SqliteMusicMixRepository(tmp_path / "verify.db")
    service = ArtistVerificationService(mb_client=mb, lb_client=lb, repository=repo, llm_client=llm)

    res1 = asyncio.run(service.verify_artist("The Prodigy"))
    assert res1.cached is False
    assert res1.verdict.verdict == "human"
    assert res1.verdict.source == "provenance_rules"
    assert res1.verdict.confidence == 0.95
    assert llm.calls == 0

    res2 = asyncio.run(service.verify_artist("the prodigy"))
    assert res2.cached is True
    assert mb.find_calls == 1


def test_post_2023_artist_with_provenance_relations_passes(tmp_path: Path) -> None:
    mb = FakeKnowledgeClient(
        hits={"Fresh Band": ArtistSearchHit(mbid="mbid-fresh", name="Fresh Band", score=100)},
        profiles={
            "mbid-fresh": ArtistProfile(
                mbid="mbid-fresh",
                name="Fresh Band",
                begin_year=2024,
                member_or_related_artists=(
                    ArtistRelation("member of band", "mbid-jane", "Jane Doe"),
                ),
                urls=(ArtistUrlRelation("bandcamp", "https://freshband.bandcamp.com"),),
            )
        },
    )
    service = ArtistVerificationService(
        mb_client=mb,
        lb_client=FakeListenBrainzClient(),
        repository=SqliteMusicMixRepository(tmp_path / "rel.db"),
    )

    res = asyncio.run(service.verify_artist("Fresh Band"))
    assert res.verdict.verdict == "human"
    assert res.verdict.source == "provenance_rules"
    assert "MusicBrainz provenance" in (res.verdict.reason or "")


def test_post_2023_artist_with_established_listenbrainz_history_passes(tmp_path: Path) -> None:
    mb = FakeKnowledgeClient(
        hits={"Indie Hit": ArtistSearchHit(mbid="mbid-indie", name="Indie Hit", score=100)},
        profiles={
            "mbid-indie": ArtistProfile(mbid="mbid-indie", name="Indie Hit", begin_year=2024)
        },
    )
    lb = FakeListenBrainzClient(
        top_recordings={
            "mbid-indie": [
                TopRecordingResult(
                    recording_mbid="r1",
                    recording_name="Real Song",
                    artist_name="Indie Hit",
                    release_name="Debut",
                    total_listen_count=820,
                    total_user_count=120,
                )
            ]
        }
    )
    service = ArtistVerificationService(
        mb_client=mb,
        lb_client=lb,
        repository=SqliteMusicMixRepository(tmp_path / "lb_pass.db"),
    )

    res = asyncio.run(service.verify_artist("Indie Hit"))
    assert res.verdict.verdict == "human"
    assert res.verdict.signals["lb_top_track_users"] == 120


def test_ai_tags_reject_even_with_external_links(tmp_path: Path) -> None:
    mb = FakeKnowledgeClient(
        hits={"Velvet Sundown": ArtistSearchHit(mbid="mbid-ai", name="Velvet Sundown", score=100)},
        profiles={
            "mbid-ai": ArtistProfile(
                mbid="mbid-ai",
                name="Velvet Sundown",
                begin_year=2025,
                tags=("suno", "indie rock"),
                urls=(ArtistUrlRelation("bandcamp", "https://velvetsundown.bandcamp.com"),),
            )
        },
    )
    service = ArtistVerificationService(
        mb_client=mb,
        lb_client=FakeListenBrainzClient(),
        repository=SqliteMusicMixRepository(tmp_path / "ai_tag.db"),
    )

    res = asyncio.run(service.verify_artist("Velvet Sundown"))
    assert res.verdict.verdict == "ai_slop"
    assert res.verdict.source == "provenance_rules"
    assert "tag:suno" in res.verdict.signals["ai_tag_matches"]


def test_high_post_2023_release_velocity_rejects_as_ai_slop(tmp_path: Path) -> None:
    spam_releases = tuple(
        ReleaseGroupSummary(
            mbid=f"rg-{i}",
            title=f"Chill Lofi Rain Vol. {i}",
            primary_type="Album",
            first_release_date=f"2025-0{i}-01",
            first_release_year=2025,
        )
        for i in range(1, 7)
    )
    mb = FakeKnowledgeClient(
        hits={"Lofi Factory": ArtistSearchHit(mbid="mbid-spam", name="Lofi Factory", score=100)},
        profiles={
            "mbid-spam": ArtistProfile(
                mbid="mbid-spam",
                name="Lofi Factory",
                earliest_release_year=2025,
                release_groups=spam_releases,
            )
        },
    )
    service = ArtistVerificationService(
        mb_client=mb,
        lb_client=FakeListenBrainzClient(),
        repository=SqliteMusicMixRepository(tmp_path / "velocity.db"),
    )

    res = asyncio.run(service.verify_artist("Lofi Factory"))
    assert res.verdict.verdict == "ai_slop"
    assert res.verdict.signals["max_albums_in_post_2023_year"] == 6


def test_suspect_artist_uses_llm_tiebreaker_and_falls_back_on_error(tmp_path: Path) -> None:
    mb = FakeKnowledgeClient()
    lb = FakeListenBrainzClient()
    repo = SqliteMusicMixRepository(tmp_path / "llm.db")

    # High LLM confidence -> human
    llm_human = FakeLLMClient(
        '```json\n{"human_confidence": 0.78, "reason": "Regional indie act"}\n```'
    )
    svc_human = ArtistVerificationService(
        mb_client=mb, lb_client=lb, repository=repo, llm_client=llm_human
    )
    res_human = asyncio.run(svc_human.verify_artist("Local Bedroom Artist"))
    assert res_human.verdict.verdict == "human"
    assert res_human.verdict.source == "llm"
    assert res_human.verdict.confidence == 0.78

    # Low LLM confidence -> ai_slop
    llm_slop = FakeLLMClient('{"human_confidence": 0.2, "reason": "Generic SEO mood-farm name"}')
    svc_slop = ArtistVerificationService(
        mb_client=mb, lb_client=lb, repository=repo, llm_client=llm_slop
    )
    res_slop = asyncio.run(svc_slop.verify_artist("Ambient Sleep Study Rain Beats"))
    assert res_slop.verdict.verdict == "ai_slop"
    assert res_slop.verdict.source == "llm"

    # LLM failure -> deterministic suspect fallback
    llm_err = FakeLLMClient(error=UpstreamError("DeepInfra timeout"))
    svc_err = ArtistVerificationService(
        mb_client=mb, lb_client=lb, repository=repo, llm_client=llm_err
    )
    res_err = asyncio.run(svc_err.verify_artist("Unknown New Project"))
    assert res_err.verdict.verdict == "suspect"
    assert res_err.verdict.source == "provenance_rules"


def test_verify_and_verdicts_api_endpoints_and_manual_override(tmp_path: Path) -> None:
    mb = FakeKnowledgeClient(
        hits={"Yonaka": ArtistSearchHit(mbid="mbid-yonaka", name="Yonaka", score=100)},
        profiles={
            "mbid-yonaka": ArtistProfile(
                mbid="mbid-yonaka",
                name="Yonaka",
                country="GB",
                begin_year=2014,
                tags=("rock", "alternative rock"),
            )
        },
    )
    repo = SqliteMusicMixRepository(tmp_path / "api.db")
    service = ArtistVerificationService(
        mb_client=mb,
        lb_client=FakeListenBrainzClient(fail_popularity=True),
        repository=repo,
    )

    app = create_app()
    app.dependency_overrides[get_verifier_service] = lambda: service
    client = TestClient(app)

    # Verify real pre-2023 artist (even if ListenBrainz popularity errors)
    resp1 = client.get("/api/v1/music/verify", params={"artist": "Yonaka"})
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["artist"] == "Yonaka"
    assert body1["verdict"] == "human"
    assert body1["cached"] is False

    # Second call hits cache
    resp2 = client.get("/api/v1/music/verify", params={"artist": "yonaka"})
    assert resp2.status_code == 200
    assert resp2.json()["cached"] is True

    # Manual override to ai_slop takes precedence even with refresh=true
    override = client.post(
        "/api/v1/music/verdicts",
        json={"artist": "Ghost AI Band", "verdict": "ai_slop", "reason": "Spotted Suno artifacts"},
    )
    assert override.status_code == 200
    assert override.json()["source"] == "manual"
    assert override.json()["verdict"] == "ai_slop"

    check_override = client.get(
        "/api/v1/music/verify",
        params={"artist": "ghost ai band", "refresh": "true"},
    )
    assert check_override.status_code == 200
    assert check_override.json()["verdict"] == "ai_slop"
    assert check_override.json()["source"] == "manual"
    assert check_override.json()["cached"] is True

    # List verdicts filtered by verdict
    listed = client.get("/api/v1/music/verdicts", params={"verdict": "ai_slop"})
    assert listed.status_code == 200
    assert [v["artist"] for v in listed.json()] == ["Ghost AI Band"]

    # Legacy Last.fm routes are gone
    assert client.get("/api/v1/music/daily").status_code == 404
    assert (
        client.get("/api/v1/music/recommendations", params={"artist": "Yonaka"}).status_code == 404
    )
    assert client.get("/api/v1/music/lastfm/users/alice/recent").status_code == 404
