from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from servertools.domains.music.mix_repository import (
    MixItemInput,
    SqliteMusicMixRepository,
)
from servertools.domains.music.mix_service import DailyMixService
from servertools.domains.music.repository import (
    SqliteScrobbleRepository,
    SqliteTrackTagRepository,
)
from servertools.domains.music.router import get_mix_service
from servertools.domains.music.verifier import ArtistVerificationService
from servertools.main import create_app


def _make_feedback_service(
    tmp_path: Path, now: datetime
) -> tuple[
    DailyMixService,
    SqliteMusicMixRepository,
    SqliteScrobbleRepository,
    SqliteTrackTagRepository,
]:
    db_file = tmp_path / "feedback.db"
    mix_repo = SqliteMusicMixRepository(db_file)
    scrobble_repo = SqliteScrobbleRepository(db_file)
    tag_repo = SqliteTrackTagRepository(db_file)
    service = DailyMixService(
        scrobble_repo=scrobble_repo,
        tag_repo=tag_repo,
        mix_repo=mix_repo,
        verdict_repo=mix_repo,
        mb_client=None,  # type: ignore[arg-type]
        lb_client=None,  # type: ignore[arg-type]
        verifier=ArtistVerificationService(
            mb_client=None,  # type: ignore[arg-type]
            lb_client=None,  # type: ignore[arg-type]
            repository=mix_repo,
        ),
        clock=lambda: now,
    )
    return service, mix_repo, scrobble_repo, tag_repo


def test_reconcile_feedback_outcomes_bridge_stats_and_idempotency(tmp_path: Path) -> None:
    day1 = datetime(2026, 12, 10, 8, 0, 0, tzinfo=UTC)
    day3 = datetime(2026, 12, 12, 8, 0, 0, tzinfo=UTC)
    now = datetime(2026, 12, 13, 10, 0, 0, tzinfo=UTC)

    service, mix_repo, scrobbles, tags = _make_feedback_service(tmp_path, now)

    # Older rotated mix (day1)
    mix1 = mix_repo.save_mix(
        profile_slug="daily",
        mix_date="2026-12-10",
        title="Mix 1",
        description="First mix",
        seed={"primary_artist": "The Prodigy"},
        adventurousness=0.5,
        created_at=day1,
        items=[
            MixItemInput(
                artist="Basic Channel",
                track="Phylyps Trak",
                bucket="bridge_wildcard",
                bridge_strategy="sonic_dna_bridge",
                bridge_genre="dub techno",
            ),
            MixItemInput(
                artist="KMFDM",
                track="Megalomaniac",
                bucket="bridge_wildcard",
                bridge_strategy="sonic_dna_bridge",
                bridge_genre="industrial rock",
            ),
            MixItemInput(
                artist="Unplayed Band",
                track="Ignored Track",
                bucket="bridge_wildcard",
                bridge_strategy="era_geo_shift",
                bridge_genre="krautrock (DE)",
            ),
            MixItemInput(
                artist="Ghost Farm",
                track="Fake Rain Beats",
                bucket="outer_orbit",
            ),
        ],
    )

    # Newer active mix (day3) — unplayed items should stay pending (outcome=None)
    mix2 = mix_repo.save_mix(
        profile_slug="daily",
        mix_date="2026-12-12",
        title="Mix 2",
        description="Active mix",
        seed={"primary_artist": "The Qemists"},
        adventurousness=0.5,
        created_at=day3,
        items=[
            MixItemInput(
                artist="Lamb",
                track="Górecki",
                bucket="bridge_wildcard",
                bridge_strategy="cross_pollination",
                bridge_genre="drum and bass + rock",
            ),
            MixItemInput(
                artist="Skipped Band",
                track="Nope Song",
                bucket="close_orbit",
            ),
        ],
    )

    # User scrobbled Basic Channel within 7d AND liked it -> 'loved'
    scrobbles.add(artist="Basic Channel", track="Phylyps Trak", played_at=day1 + timedelta(days=1))
    tags.add_tag(artist="Basic Channel", track="Phylyps Trak", tag="liked")

    # User scrobbled KMFDM within 7d -> 'played'
    scrobbles.add(artist="KMFDM", track="Megalomaniac", played_at=day1 + timedelta(days=2))

    # User tagged Ghost Farm as ai-slop -> 'ai_slop' + auto-flagged in artist_verdicts
    tags.add_tag(artist="Ghost Farm", track="Fake Rain Beats", tag="ai-slop")

    # User explicitly tagged Skipped Band on the active mix as 'skip' -> 'skipped'
    tags.add_tag(artist="Skipped Band", track="Nope Song", tag="skip")

    res1 = service.reconcile_feedback(lookback_days=30)
    assert res1.mixes_scanned == 2
    assert res1.items_scanned == 6
    assert res1.items_updated == 5  # Lamb stays pending (None) on active mix2
    assert res1.loved_count == 1
    assert res1.played_count == 1
    assert res1.skipped_count == 2  # Unplayed Band (rotated) + Skipped Band (tag)
    assert res1.ai_slop_count == 1
    assert res1.verdicts_flagged_ai_slop == 1

    # Verify individual outcomes persisted
    refreshed_m1 = mix_repo.get_mix(mix1.id)
    assert refreshed_m1 is not None
    assert [i.outcome for i in refreshed_m1.items] == ["loved", "played", "skipped", "ai_slop"]

    refreshed_m2 = mix_repo.get_mix(mix2.id)
    assert refreshed_m2 is not None
    assert [i.outcome for i in refreshed_m2.items] == [None, "skipped"]

    # Ghost Farm was auto-added to artist_verdicts as manual ai_slop
    verdict = mix_repo.get_verdict("Ghost Farm")
    assert verdict is not None
    assert verdict.verdict == "ai_slop"
    assert verdict.source == "manual"

    # Bridge stats accurately aggregated
    stats_map = {(s.bridge_strategy, s.bridge_genre): s for s in res1.bridge_stats}
    assert stats_map[("sonic_dna_bridge", "dub techno")].loved_count == 1
    assert stats_map[("sonic_dna_bridge", "dub techno")].played_count == 1
    assert stats_map[("sonic_dna_bridge", "industrial rock")].played_count == 1
    assert stats_map[("era_geo_shift", "krautrock (de)")].skipped_count == 1
    assert stats_map[("cross_pollination", "drum and bass + rock")].shown_count == 1
    assert stats_map[("cross_pollination", "drum and bass + rock")].skipped_count == 0

    # Idempotency: running reconcile_feedback a second time updates 0 rows and keeps counts stable
    res2 = service.reconcile_feedback(lookback_days=30)
    assert res2.items_updated == 0
    assert res2.verdicts_flagged_ai_slop == 0
    stats_map2 = {(s.bridge_strategy, s.bridge_genre): s for s in res2.bridge_stats}
    assert stats_map2[("sonic_dna_bridge", "dub techno")].loved_count == 1
    assert stats_map2[("sonic_dna_bridge", "dub techno")].shown_count == 1


def test_reconcile_feedback_and_bridge_stats_api_endpoints(tmp_path: Path) -> None:
    now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=UTC)
    service, mix_repo, scrobbles, _ = _make_feedback_service(tmp_path, now)

    created = now - timedelta(days=1)
    mix_repo.save_mix(
        profile_slug="daily",
        mix_date="2026-12-23",
        title="High Voltage",
        description="Desc",
        seed={"primary_artist": "The Qemists"},
        adventurousness=0.5,
        created_at=created,
        items=[
            MixItemInput(
                artist="Психея",
                track="Бесконечный стук шагов",
                bucket="bridge_wildcard",
                bridge_strategy="sonic_dna_bridge",
                bridge_genre="digital hardcore",
            )
        ],
    )
    scrobbles.add(
        artist="Психея",
        track="Бесконечный стук шагов",
        played_at=created + timedelta(hours=3),
    )

    app = create_app()
    app.dependency_overrides[get_mix_service] = lambda: service
    client = TestClient(app)

    resp = client.post("/api/v1/music/mixes/reconcile-feedback")
    assert resp.status_code == 200
    body = resp.json()
    assert body["mixes_scanned"] == 1
    assert body["items_updated"] == 1
    assert body["played_count"] == 1
    assert body["bridge_stats"][0]["bridge_genre"] == "digital hardcore"
    assert body["bridge_stats"][0]["played_count"] == 1

    stats_resp = client.get("/api/v1/music/bridge-stats")
    assert stats_resp.status_code == 200
    assert len(stats_resp.json()) == 1
    assert stats_resp.json()[0]["bridge_strategy"] == "sonic_dna_bridge"
