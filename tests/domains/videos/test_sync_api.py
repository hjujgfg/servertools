import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from servertools.core.config import Settings, get_settings
from servertools.core.exceptions import UpstreamError
from servertools.domains.videos.cli import run_sync
from servertools.domains.videos.clients import (
    DiscoveredCandidate,
    YouTubeChannelMeta,
    YouTubeComment,
    YouTubeVideoMeta,
)
from servertools.domains.videos.repository import SqliteVideoRepository
from servertools.domains.videos.router import get_video_service
from servertools.domains.videos.service import SyncOutcome, VideoDiscoveryService
from servertools.main import create_app


class FakeYouTubeClient:
    def __init__(
        self,
        videos: dict[str, YouTubeVideoMeta],
        channels: dict[str, YouTubeChannelMeta],
        comments: dict[str, list[YouTubeComment]] | None = None,
    ) -> None:
        self._videos = videos
        self._channels = channels
        self._comments = comments or {}
        self.video_calls = 0
        self.channel_calls = 0
        self.comment_calls = 0

    async def get_videos(self, video_ids: Sequence[str]) -> list[YouTubeVideoMeta]:
        self.video_calls += 1
        return [self._videos[vid] for vid in video_ids if vid in self._videos]

    async def get_channels(self, channel_ids: Sequence[str]) -> list[YouTubeChannelMeta]:
        self.channel_calls += 1
        return [self._channels[cid] for cid in channel_ids if cid in self._channels]

    async def get_top_comments(
        self, video_id: str, *, max_results: int = 20
    ) -> list[YouTubeComment]:
        self.comment_calls += 1
        return self._comments.get(video_id, [])[:max_results]


class FakeRssClient:
    def __init__(self, by_channel: dict[str, list[DiscoveredCandidate]]) -> None:
        self._by_channel = by_channel

    async def fetch_channel_videos(self, channel_id: str) -> list[DiscoveredCandidate]:
        return list(self._by_channel.get(channel_id, []))


class FakeLemmyClient:
    def __init__(
        self,
        by_community: dict[str, list[DiscoveredCandidate]],
        failing_communities: set[str] | None = None,
    ) -> None:
        self._by_community = by_community
        self._failing_communities = failing_communities or set()

    async def fetch_community_videos(
        self, community: str, *, limit: int = 40
    ) -> list[DiscoveredCandidate]:
        if community in self._failing_communities:
            raise UpstreamError(f"Lemmy {community} HTTP 503")
        return list(self._by_community.get(community, []))[:limit]


class FakeLobstersClient:
    def __init__(self, candidates: list[DiscoveredCandidate]) -> None:
        self._candidates = candidates

    async def fetch_videos(self, *, min_score: int = 5) -> list[DiscoveredCandidate]:
        return list(self._candidates)


class FakeHnClient:
    def __init__(self, candidates: list[DiscoveredCandidate]) -> None:
        self._candidates = candidates

    async def fetch_videos(
        self, *, min_points: int = 30, limit: int = 50, lookback_days: int = 14
    ) -> list[DiscoveredCandidate]:
        return list(self._candidates)[:limit]


class FakeLLMClient:
    def __init__(self, replies: dict[str, dict[str, object]]) -> None:
        self._replies = replies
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
        for marker, payload in self._replies.items():
            if marker in user:
                return json.dumps(payload)
        raise AssertionError(f"Unexpected LLM prompt: {user[:100]}")


def _build_sync_harness(
    tmp_path: Path,
    *,
    daily_quota_budget: int = 2500,
    daily_llm_limit: int = 25,
) -> tuple[TestClient, FakeYouTubeClient, FakeLLMClient, SqliteVideoRepository]:
    now = datetime(2026, 12, 22, 18, 0, tzinfo=UTC)
    db_file = tmp_path / "sync.db"
    repo = SqliteVideoRepository(db_file)
    repo.add_source(kind="seed_channel", value="UC_seed_01")
    repo.add_source(kind="lemmy", value="mealtimevideos@lemmy.world")
    repo.add_source(kind="lemmy", value="flakycomm@lemmy.world")
    repo.add_source(kind="lobsters", value="5")
    repo.add_source(kind="hn", value="30")

    videos = {
        "seedVid0001": YouTubeVideoMeta(
            video_id="seedVid0001",
            channel_id="UC_seed_01",
            channel_title="LEMMiNO",
            title="Deep Space Radio Mystery",
            description="00:00 Intro\nReferences included.",
            published_at=datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
            duration_seconds=3200,
            thumbnail_url="https://img/seed.jpg",
            views=2_400_000,
            likes=180_000,
            comments=12_000,
            default_audio_language="en",
        ),
        "gemVid00001": YouTubeVideoMeta(
            video_id="gemVid00001",
            channel_id="UC_unk_001",
            channel_title="Orthopraxia",
            title="The Forgotten Baltic Cable Incident",
            description="00:00 Intro\nMaritime court logs.",
            published_at=datetime(2026, 12, 19, 12, 0, tzinfo=UTC),
            duration_seconds=2100,
            thumbnail_url="https://img/gem.jpg",
            views=250_000,
            likes=21_000,
            comments=1_900,
            default_audio_language="en",
        ),
        "shortVid001": YouTubeVideoMeta(
            video_id="shortVid001",
            channel_id="UC_unk_002",
            channel_title="ClipChannel",
            title="Quick 2 minute clip",
            description="Short clip",
            published_at=datetime(2026, 12, 21, 12, 0, tzinfo=UTC),
            duration_seconds=120,
            thumbnail_url="https://img/short.jpg",
            views=500_000,
            likes=30_000,
            comments=1_000,
            default_audio_language="en",
        ),
    }
    channels = {
        "UC_seed_01": YouTubeChannelMeta(
            channel_id="UC_seed_01",
            name="LEMMiNO",
            subscriber_count=5_900_000,
            video_count=170,
            published_at=datetime(2012, 1, 1, tzinfo=UTC),
            uploads_playlist_id="UU_seed_01",
        ),
        "UC_unk_001": YouTubeChannelMeta(
            channel_id="UC_unk_001",
            name="Orthopraxia",
            subscriber_count=12_000,
            video_count=6,
            published_at=datetime(2024, 6, 1, tzinfo=UTC),
            uploads_playlist_id="UU_unk_001",
        ),
        "UC_unk_002": YouTubeChannelMeta(
            channel_id="UC_unk_002",
            name="ClipChannel",
            subscriber_count=100_000,
            video_count=400,
            published_at=datetime(2023, 1, 1, tzinfo=UTC),
            uploads_playlist_id="UU_unk_002",
        ),
    }
    comments = {
        "seedVid0001": [YouTubeComment(author="a", text="Masterpiece 3D visuals", likes=500)],
        "gemVid00001": [YouTubeComment(author="b", text="How does this have 12k subs?", likes=300)],
    }
    rss = FakeRssClient(
        {
            "UC_seed_01": [DiscoveredCandidate(video_id="seedVid0001", discovered_via="seed_rss")],
        }
    )
    lemmy = FakeLemmyClient(
        {
            "mealtimevideos@lemmy.world": [
                DiscoveredCandidate(
                    video_id="gemVid00001",
                    discovered_via="lemmy:mealtimevideos@lemmy.world",
                    score_hint=340,
                )
            ],
        },
        failing_communities={"flakycomm@lemmy.world"},
    )
    lobsters = FakeLobstersClient(
        [
            DiscoveredCandidate(video_id="gemVid00001", discovered_via="lobsters", score_hint=25),
        ]
    )
    hn = FakeHnClient(
        [
            DiscoveredCandidate(video_id="shortVid001", discovered_via="hn", score_hint=95),
            DiscoveredCandidate(video_id="gemVid00001", discovered_via="hn", score_hint=120),
        ]
    )
    llm = FakeLLMClient(
        {
            "Deep Space Radio": {
                "craft_score": 9.4,
                "slop_flags": [],
                "pitch": "An atmospheric investigation of unexplained interstellar signals.",
                "why_notable": "Primary observatory records and stellar 3D timeline visuals.",
                "language": "en",
                "topics": ["space", "history"],
                "experience_mode": "visual",
            },
            "Baltic Cable": {
                "craft_score": 8.9,
                "slop_flags": [],
                "pitch": "Forensic breakdown of an obscure undersea infrastructure failure.",
                "why_notable": "20x sub breakout; viewers praise original maritime filings.",
                "language": "en",
                "topics": ["geopolitics", "cybersecurity"],
                "experience_mode": "visual",
            },
        }
    )
    yt = FakeYouTubeClient(videos, channels, comments)
    service = VideoDiscoveryService(
        repository=repo,
        youtube_client=yt,
        llm_client=llm,
        rss_client=rss,
        lemmy_client=lemmy,
        lobsters_client=lobsters,
        hn_client=hn,
        daily_quota_budget=daily_quota_budget,
        daily_llm_limit=daily_llm_limit,
        clock=lambda: now,
    )

    app = create_app()
    app.dependency_overrides[get_video_service] = lambda: service
    app.dependency_overrides[get_settings] = lambda: Settings(
        db_path=str(db_file),
        videos_daily_quota_budget=daily_quota_budget,
        videos_daily_llm_limit=daily_llm_limit,
    )
    return TestClient(app), yt, llm, repo


def test_sources_crud_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "sources.db"
    repo = SqliteVideoRepository(db_file)
    yt = FakeYouTubeClient({}, {})
    llm = FakeLLMClient({})
    service = VideoDiscoveryService(repository=repo, youtube_client=yt, llm_client=llm)

    app = create_app()
    app.dependency_overrides[get_video_service] = lambda: service
    app.dependency_overrides[get_settings] = lambda: Settings(db_path=str(db_file))
    client = TestClient(app)

    # First GET seeds defaults automatically when empty
    initial = client.get("/api/v1/videos/sources")
    assert initial.status_code == 200
    assert len(initial.json()) >= 15

    # Explicit POST /sources/seed is idempotent (0 newly added since already seeded)
    seeded = client.post("/api/v1/videos/sources/seed")
    assert seeded.status_code == 200
    assert seeded.json() == {"added": 0}

    # Add Lemmy community with leading c/ gets normalized with default instance & deduplicated
    r1 = client.post(
        "/api/v1/videos/sources",
        json={"kind": "lemmy", "value": "c/EngineeringPorn"},
    )
    assert r1.status_code == 200
    assert r1.json()["value"] == "EngineeringPorn@lemmy.world"
    assert r1.json()["created"] is True
    src_id = r1.json()["id"]

    r_dup = client.post(
        "/api/v1/videos/sources",
        json={"kind": "lemmy", "value": "engineeringporn@lemmy.world"},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["created"] is False

    # Invalid Lobste.rs value returns 400
    bad_lob = client.post(
        "/api/v1/videos/sources",
        json={"kind": "lobsters", "value": "not-a-number"},
    )
    assert bad_lob.status_code == 400

    # Delete source
    deleted = client.delete(f"/api/v1/videos/sources/{src_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True}

    deleted_again = client.delete(f"/api/v1/videos/sources/{src_id}")
    assert deleted_again.status_code == 200
    assert deleted_again.json() == {"deleted": False}


def test_sync_pipeline_and_stats_end_to_end(tmp_path: Path) -> None:
    client, yt, llm, repo = _build_sync_harness(tmp_path)

    resp = client.post("/api/v1/videos/sync", json={"max_llm_judgements": 10})
    assert resp.status_code == 200
    body = resp.json()
    assert body["sources_polled"] == 4
    assert len(body["source_errors"]) == 1
    assert "flakycomm" in body["source_errors"][0]
    assert body["candidates_found"] == 3
    assert body["new_candidates"] == 3
    assert body["stage1_passed"] == 2
    assert body["videos_scored"] == 2
    assert body["videos_rejected"] == 1  # shortVid001 filtered out at Stage 1
    # 1 videos.list + 1 channels.list + 2 commentThreads.list = 4 quota units
    assert body["youtube_quota_used"] == 4
    assert llm.calls == 2

    # Seed channel automatically marked 'seed'; unknown channel stays 'discovered'
    seed_ch = repo.get_channel("UC_seed_01")
    unk_ch = repo.get_channel("UC_unk_001")
    assert seed_ch is not None and seed_ch.trust_state == "seed"
    assert unk_ch is not None and unk_ch.trust_state == "discovered"

    # Second sync skips all already-seen videos and uses 0 YouTube quota / 0 LLM calls
    resp2 = client.post("/api/v1/videos/sync")
    assert resp2.status_code == 200
    assert resp2.json()["new_candidates"] == 0
    assert resp2.json()["youtube_quota_used"] == 0
    assert llm.calls == 2

    # Unknown-channels-only feed returns just the breakout gem
    gems_feed = client.get("/api/v1/videos/feed", params={"unknown_channels_only": "true"})
    assert gems_feed.status_code == 200
    assert [v["video_id"] for v in gems_feed.json()["items"]] == ["gemVid00001"]

    # Stats endpoint reflects quota, scored/rejected totals, top topics, and last run
    stats = client.get("/api/v1/videos/stats")
    assert stats.status_code == 200
    s = stats.json()
    assert s["quota_used_today"] == 4
    assert s["videos_scored_today"] == 2
    assert s["total_scored_videos"] == 2
    assert s["total_rejected_videos"] == 1
    assert s["total_channels"] == 3
    assert {t["topic"] for t in s["top_topics"]} == {
        "cybersecurity",
        "geopolitics",
        "history",
        "space",
    }
    assert s["last_run"]["id"] == resp2.json()["run_id"]


def test_sync_respects_llm_limit(tmp_path: Path) -> None:
    client, _, llm, _ = _build_sync_harness(tmp_path, daily_llm_limit=1)

    resp = client.post("/api/v1/videos/sync")
    assert resp.status_code == 200
    assert resp.json()["stage1_passed"] == 2
    assert resp.json()["videos_scored"] == 1
    assert resp.json()["backlog_scored"] == 0
    assert llm.calls == 1


def test_sync_drains_unscored_candidate_backlog(tmp_path: Path) -> None:
    client, yt, llm, repo = _build_sync_harness(tmp_path, daily_llm_limit=10)

    # Run 1 caps LLM judgements to 1 -> leaves 1 unscored 'candidate' in SQLite backlog
    resp1 = client.post("/api/v1/videos/sync", json={"max_llm_judgements": 1})
    assert resp1.status_code == 200
    b1 = resp1.json()
    assert b1["stage1_passed"] == 2
    assert b1["videos_scored"] == 1
    assert b1["backlog_scored"] == 0
    assert len(repo.list_unscored_candidates(limit=10)) == 1

    # Run 2 discovers 0 new videos, drains the remaining candidate from backlog
    resp2 = client.post("/api/v1/videos/sync", json={"max_llm_judgements": 5})
    assert resp2.status_code == 200
    b2 = resp2.json()
    assert b2["new_candidates"] == 0
    assert b2["videos_scored"] == 1
    assert b2["backlog_scored"] == 1
    # 1 videos.list batch + 1 commentThreads.list = 2 quota units (0 channels.list!)
    assert b2["youtube_quota_used"] == 2
    assert llm.calls == 2
    assert repo.list_unscored_candidates(limit=10) == []

    # Both scored videos now appear in the feed
    feed = client.get("/api/v1/videos/feed")
    assert feed.status_code == 200
    assert feed.json()["total"] == 2


def test_sync_rejects_deleted_backlog_video(tmp_path: Path) -> None:
    client, yt, llm, repo = _build_sync_harness(tmp_path, daily_llm_limit=10)

    resp1 = client.post("/api/v1/videos/sync", json={"max_llm_judgements": 1})
    assert resp1.status_code == 200
    remaining = repo.list_unscored_candidates(limit=10)
    assert len(remaining) == 1
    deleted_vid = remaining[0].video.video_id

    # Simulate video becoming deleted/private on YouTube before next sync
    del yt._videos[deleted_vid]

    resp2 = client.post("/api/v1/videos/sync", json={"max_llm_judgements": 5})
    assert resp2.status_code == 200
    assert resp2.json()["videos_scored"] == 0
    assert resp2.json()["backlog_scored"] == 0
    assert resp2.json()["videos_rejected"] == 1
    assert repo.list_unscored_candidates(limit=10) == []
    stored = repo.get_video(deleted_vid)
    assert stored is not None and stored.video.status == "rejected"


def test_cli_run_sync_prints_json_summary(monkeypatch, capsys) -> None:
    now = datetime(2026, 12, 22, 18, 0, tzinfo=UTC)
    captured: dict[str, object] = {}

    async def fake_execute_sync(
        settings: Settings,
        *,
        max_quota_units: int | None = None,
        max_llm_judgements: int | None = None,
        max_search_probes: int | None = None,
        seed_defaults: bool = False,
    ) -> SyncOutcome:
        captured["max_quota_units"] = max_quota_units
        captured["max_llm_judgements"] = max_llm_judgements
        captured["max_search_probes"] = max_search_probes
        captured["seed_defaults"] = seed_defaults
        return SyncOutcome(
            run_id=7,
            started_at=now,
            finished_at=now,
            sources_polled=4,
            source_errors=(),
            candidates_found=12,
            new_candidates=5,
            stage1_passed=3,
            videos_scored=2,
            videos_rejected=2,
            youtube_quota_used=104,
            search_probes_run=1,
            hops_expanded=2,
            backlog_scored=1,
        )

    monkeypatch.setattr("servertools.domains.videos.cli.execute_sync", fake_execute_sync)
    run_sync(
        ["--max-quota", "500", "--max-llm", "10", "--max-search-probes", "2", "--seed-defaults"]
    )

    out = json.loads(capsys.readouterr().out)
    assert out["run_id"] == 7
    assert out["videos_scored"] == 2
    assert out["backlog_scored"] == 1
    assert out["search_probes_run"] == 1
    assert out["hops_expanded"] == 2
    assert captured == {
        "max_quota_units": 500,
        "max_llm_judgements": 10,
        "max_search_probes": 2,
        "seed_defaults": True,
    }
