import asyncio
import json
import random
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from servertools.core.config import Settings, get_settings
from servertools.domains.videos.clients import (
    DiscoveredCandidate,
    YouTubeChannelMeta,
    YouTubeComment,
    YouTubeDataClient,
    YouTubeVideoMeta,
    extract_youtube_channel_refs_from_text,
)
from servertools.domains.videos.repository import (
    SqliteVideoRepository,
    VideoChannelRecord,
    VideoRecord,
)
from servertools.domains.videos.router import get_video_service
from servertools.domains.videos.scoring import parse_craft_judgement
from servertools.domains.videos.service import VideoDiscoveryService
from servertools.main import create_app


class FakePhase3YouTubeClient:
    def __init__(
        self,
        *,
        videos: dict[str, YouTubeVideoMeta],
        channels: dict[str, YouTubeChannelMeta],
        comments: dict[str, list[YouTubeComment]] | None = None,
        search_results: dict[str, list[DiscoveredCandidate]] | None = None,
        featured_channels: dict[str, list[str]] | None = None,
        handles: dict[str, str] | None = None,
    ) -> None:
        self._videos = videos
        self._channels = channels
        self._comments = comments or {}
        self._search_results = search_results or {}
        self._featured = featured_channels or {}
        self._handles = {k.lower().lstrip("@"): v for k, v in (handles or {}).items()}
        self.search_queries_called: list[str] = []
        self.featured_called: list[str] = []
        self.handles_called: list[str] = []

    async def get_videos(self, video_ids: Sequence[str]) -> list[YouTubeVideoMeta]:
        return [self._videos[vid] for vid in video_ids if vid in self._videos]

    async def get_channels(self, channel_ids: Sequence[str]) -> list[YouTubeChannelMeta]:
        return [self._channels[cid] for cid in channel_ids if cid in self._channels]

    async def get_top_comments(
        self, video_id: str, *, max_results: int = 20
    ) -> list[YouTubeComment]:
        return self._comments.get(video_id, [])[:max_results]

    async def search_videos(
        self,
        query: str,
        *,
        video_duration: str = "long",
        published_after: datetime | None = None,
        max_results: int = 50,
        relevance_language: str | None = None,
    ) -> list[DiscoveredCandidate]:
        self.search_queries_called.append(query)
        return list(self._search_results.get(query, []))[:max_results]

    async def get_featured_channels(self, channel_id: str) -> list[str]:
        self.featured_called.append(channel_id)
        return list(self._featured.get(channel_id, []))

    async def resolve_channel_handle(self, handle: str) -> str | None:
        self.handles_called.append(handle)
        return self._handles.get(handle.lower().lstrip("@"))


class FakeRssClient:
    def __init__(self, by_channel: dict[str, list[DiscoveredCandidate]]) -> None:
        self._by_channel = by_channel

    async def fetch_channel_videos(self, channel_id: str) -> list[DiscoveredCandidate]:
        return list(self._by_channel.get(channel_id, []))


class FakeLLMClient:
    def __init__(self, replies: dict[str, dict[str, object]]) -> None:
        self._replies = replies

    async def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
    ) -> str:
        for marker, payload in self._replies.items():
            if marker in user:
                return json.dumps(payload)
        raise AssertionError(f"Unexpected LLM prompt: {user[:100]}")


def test_extract_youtube_channel_refs_from_text() -> None:
    desc = (
        "Inspired by https://www.youtube.com/channel/UCRcgy6GzDeccI7dkbbBna3Q "
        "and https://youtube.com/@fern-tv plus dup https://www.youtube.com/@FERN-TV"
    )
    cids, handles = extract_youtube_channel_refs_from_text(desc)
    assert cids == ["UCRcgy6GzDeccI7dkbbBna3Q"]
    assert handles == ["@fern-tv"]


def test_youtube_client_search_featured_and_handle_resolution() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == "yt-test-key"
        if request.url.path.endswith("/search"):
            assert request.url.params.get("videoDuration") == "long"
            assert request.url.params.get("type") == "video"
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": {"videoId": "srchVid0001"},
                            "snippet": {"title": "Deep Dive into BGP Hijacks"},
                        }
                    ]
                },
            )
        if request.url.path.endswith("/channelSections"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "contentDetails": {
                                "channels": [
                                    "UC_self_channel",
                                    "UC_feat_001",
                                    "UC_feat_002",
                                ]
                            }
                        }
                    ]
                },
            )
        if request.url.path.endswith("/channels"):
            assert request.url.params.get("forHandle") == "Orthopraxia"
            return httpx.Response(200, json={"items": [{"id": "UC_ortho_12345678901234"}]})
        return httpx.Response(404)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = YouTubeDataClient(api_key="yt-test-key", http_client=http)
            found = await client.search_videos(
                "cybersecurity documentary",
                published_after=datetime(2026, 10, 1, tzinfo=UTC),
            )
            featured = await client.get_featured_channels("UC_self_channel")
            resolved = await client.resolve_channel_handle("@Orthopraxia")

        assert len(found) == 1
        assert found[0].video_id == "srchVid0001"
        assert found[0].discovered_via == "search_probe"
        assert featured == ["UC_feat_001", "UC_feat_002"]
        assert resolved == "UC_ortho_12345678901234"

    asyncio.run(_run())


def test_parse_craft_judgement_extracts_recommended_channels() -> None:
    raw = json.dumps(
        {
            "craft_score": 8.9,
            "slop_flags": [],
            "pitch": "Deep dive into satellite telemetry.",
            "why_notable": "Viewers compare it to LEMMiNO.",
            "language": "en",
            "topics": ["space"],
            "experience_mode": "visual",
            "recommended_channels": ["@BarelySociable", "Nexpo", "@barelysociable"],
        }
    )
    judgement = parse_craft_judgement(raw)
    assert judgement.recommended_channels == ("@BarelySociable", "Nexpo")


def test_two_hop_expansion_and_rotating_search_probes(tmp_path: Path) -> None:
    now = [datetime(2026, 12, 22, 18, 0, tzinfo=UTC)]
    db_file = tmp_path / "phase3_sync.db"
    repo = SqliteVideoRepository(db_file)
    repo.add_source(kind="search_query", value="cybersecurity documentary")
    repo.add_source(kind="search_query", value="engineering disaster deep dive")

    videos = {
        "anchorVid01": YouTubeVideoMeta(
            video_id="anchorVid01",
            channel_id="UC_anchor_01",
            channel_title="AnchorCreator",
            title="Anchor Investigation",
            description=(
                "Follow-up to https://youtu.be/descVid0001 and "
                "credits to https://www.youtube.com/@CollabHandle"
            ),
            published_at=datetime(2026, 12, 10, tzinfo=UTC),
            duration_seconds=2400,
            thumbnail_url=None,
            views=200_000,
            likes=18_000,
            comments=1_500,
            default_audio_language="en",
        ),
        "descVid0001": YouTubeVideoMeta(
            video_id="descVid0001",
            channel_id="UC_desc_001",
            channel_title="CitedCreator",
            title="Cited Description Gem",
            description="Primary documents.",
            published_at=datetime(2026, 12, 12, tzinfo=UTC),
            duration_seconds=1800,
            thumbnail_url=None,
            views=150_000,
            likes=12_000,
            comments=900,
            default_audio_language="en",
        ),
        "handleVid01": YouTubeVideoMeta(
            video_id="handleVid01",
            channel_id="UC_collab_01",
            channel_title="CollabCreator",
            title="Collaborator Deep Dive",
            description="Original field interviews.",
            published_at=datetime(2026, 12, 14, tzinfo=UTC),
            duration_seconds=2200,
            thumbnail_url=None,
            views=90_000,
            likes=7_500,
            comments=600,
            default_audio_language="en",
        ),
        "commentVid1": YouTubeVideoMeta(
            video_id="commentVid1",
            channel_id="UC_comm_001",
            channel_title="CommentMentioned",
            title="Comment Recommended Essay",
            description="Detailed archival audio.",
            published_at=datetime(2026, 12, 15, tzinfo=UTC),
            duration_seconds=1600,
            thumbnail_url=None,
            views=120_000,
            likes=10_000,
            comments=700,
            default_audio_language="en",
        ),
        "featVid0001": YouTubeVideoMeta(
            video_id="featVid0001",
            channel_id="UC_feat_001",
            channel_title="FeaturedCreator",
            title="Featured Channel Doc",
            description="Map animations.",
            published_at=datetime(2026, 12, 16, tzinfo=UTC),
            duration_seconds=2500,
            thumbnail_url=None,
            views=180_000,
            likes=14_000,
            comments=800,
            default_audio_language="en",
        ),
        "probeVid001": YouTubeVideoMeta(
            video_id="probeVid001",
            channel_id="UC_probe_01",
            channel_title="ProbeCreator",
            title="Search Probe Cyber Doc",
            description="Forensic packet captures.",
            published_at=datetime(2026, 12, 18, tzinfo=UTC),
            duration_seconds=2700,
            thumbnail_url=None,
            views=110_000,
            likes=9_500,
            comments=750,
            default_audio_language="en",
        ),
        "probeVid002": YouTubeVideoMeta(
            video_id="probeVid002",
            channel_id="UC_probe_02",
            channel_title="ProbeCreator2",
            title="Search Probe Engineering Doc",
            description="Structural blueprints.",
            published_at=datetime(2026, 12, 19, tzinfo=UTC),
            duration_seconds=2900,
            thumbnail_url=None,
            views=130_000,
            likes=11_000,
            comments=820,
            default_audio_language="en",
        ),
    }
    channels = {
        cid: YouTubeChannelMeta(
            channel_id=cid,
            name=f"Channel {cid}",
            subscriber_count=15_000,
            video_count=12,
            published_at=datetime(2024, 1, 1, tzinfo=UTC),
            uploads_playlist_id=f"UU_{cid}",
        )
        for cid in {v.channel_id for v in videos.values()}
    }
    yt = FakePhase3YouTubeClient(
        videos=videos,
        channels=channels,
        search_results={
            "cybersecurity documentary": [
                DiscoveredCandidate(video_id="probeVid001", discovered_via="search_probe")
            ],
            "engineering disaster deep dive": [
                DiscoveredCandidate(video_id="probeVid002", discovered_via="search_probe")
            ],
        },
        featured_channels={"UC_anchor_01": ["UC_feat_001"]},
        handles={
            "CollabHandle": "UC_collab_01",
            "CommentGem": "UC_comm_001",
        },
    )
    rss = FakeRssClient(
        {
            "UC_collab_01": [
                DiscoveredCandidate(video_id="handleVid01", discovered_via="seed_rss")
            ],
            "UC_comm_001": [DiscoveredCandidate(video_id="commentVid1", discovered_via="seed_rss")],
            "UC_feat_001": [DiscoveredCandidate(video_id="featVid0001", discovered_via="seed_rss")],
        }
    )
    llm = FakeLLMClient(
        {
            "Anchor Investigation": {
                "craft_score": 9.1,
                "slop_flags": [],
                "pitch": "Anchor pitch.",
                "why_notable": "Great anchor.",
                "language": "en",
                "topics": ["cybersecurity"],
                "experience_mode": "visual",
                "recommended_channels": ["@CommentGem"],
            },
            "Cited Description": {
                "craft_score": 8.4,
                "slop_flags": [],
                "pitch": "Desc pitch.",
                "why_notable": "Cited gem.",
                "language": "en",
                "topics": ["history"],
                "experience_mode": "hybrid",
            },
            "Collaborator Deep": {
                "craft_score": 8.6,
                "slop_flags": [],
                "pitch": "Collab pitch.",
                "why_notable": "Collab gem.",
                "language": "en",
                "topics": ["cybersecurity"],
                "experience_mode": "visual",
            },
            "Comment Recommended": {
                "craft_score": 8.7,
                "slop_flags": [],
                "pitch": "Comment pitch.",
                "why_notable": "Recommended in comments.",
                "language": "en",
                "topics": ["media-essay"],
                "experience_mode": "listening",
            },
            "Featured Channel": {
                "craft_score": 8.5,
                "slop_flags": [],
                "pitch": "Featured pitch.",
                "why_notable": "Featured creator.",
                "language": "en",
                "topics": ["geopolitics"],
                "experience_mode": "visual",
            },
            "Search Probe Cyber": {
                "craft_score": 8.3,
                "slop_flags": [],
                "pitch": "Probe 1 pitch.",
                "why_notable": "Found via search probe.",
                "language": "en",
                "topics": ["cybersecurity"],
                "experience_mode": "visual",
            },
            "Search Probe Engineering": {
                "craft_score": 8.8,
                "slop_flags": [],
                "pitch": "Probe 2 pitch.",
                "why_notable": "Found via rotated probe.",
                "language": "en",
                "topics": ["engineering-disaster"],
                "experience_mode": "visual",
            },
        }
    )

    service = VideoDiscoveryService(
        repository=repo,
        youtube_client=yt,
        llm_client=llm,
        rss_client=rss,
        clock=lambda: now[0],
        rng=random.Random(42),
    )
    app = create_app()
    app.dependency_overrides[get_video_service] = lambda: service
    app.dependency_overrides[get_settings] = lambda: Settings(db_path=str(db_file))
    client = TestClient(app)

    # 1. Inspect anchor video -> enqueues description video, description @handle, comment @handle
    insp = client.post("/api/v1/videos/inspect", json={"url_or_id": "anchorVid01"})
    assert insp.status_code == 200

    # 2. Mark anchor as loved -> enqueues featured_channel hop for UC_anchor_01
    fb = client.post("/api/v1/videos/anchorVid01/feedback", json={"state": "loved"})
    assert fb.status_code == 200

    # 3. Run sync with max_search_probes=1 -> expands all 4 hops + runs first search probe only
    sync1 = client.post("/api/v1/videos/sync", json={"max_search_probes": 1})
    assert sync1.status_code == 200
    b1 = sync1.json()
    assert b1["hops_expanded"] == 4
    assert b1["search_probes_run"] == 1
    assert b1["videos_scored"] == 5
    assert yt.search_queries_called == ["cybersecurity documentary"]
    assert yt.featured_called == ["UC_anchor_01"]
    assert set(yt.handles_called) == {"@CollabHandle", "@CommentGem"}

    # Verify discovered_via provenance for each expanded video
    assert repo.get_video("descVid0001").video.discovered_via == "description_hop"  # type: ignore[union-attr]
    assert repo.get_video("handleVid01").video.discovered_via == "description_hop"  # type: ignore[union-attr]
    assert repo.get_video("commentVid1").video.discovered_via == "comment_hop"  # type: ignore[union-attr]
    assert repo.get_video("featVid0001").video.discovered_via == "featured_hop"  # type: ignore[union-attr]
    assert repo.get_video("probeVid001").video.discovered_via == "search_probe"  # type: ignore[union-attr]

    # 4. Run sync again with max_search_probes=1 -> hops already processed, rotates to 2nd query!
    now[0] += timedelta(hours=1)
    sync2 = client.post("/api/v1/videos/sync", json={"max_search_probes": 1})
    assert sync2.status_code == 200
    b2 = sync2.json()
    assert b2["hops_expanded"] == 0
    assert b2["search_probes_run"] == 1
    assert b2["videos_scored"] == 1
    assert yt.search_queries_called == [
        "cybersecurity documentary",
        "engineering disaster deep dive",
    ]


def test_pick_and_gems_endpoints(tmp_path: Path) -> None:
    now = [datetime(2026, 12, 22, 18, 0, tzinfo=UTC)]
    db_file = tmp_path / "pick_gems.db"
    repo = SqliteVideoRepository(db_file)

    repo.upsert_channel(
        VideoChannelRecord(
            channel_id="UC_seed",
            name="LEMMiNO",
            subscriber_count=5_900_000,
            video_count=170,
            published_at=datetime(2012, 1, 1, tzinfo=UTC),
            uploads_playlist_id="UU_seed",
            trust_state="seed",
        )
    )
    repo.upsert_channel(
        VideoChannelRecord(
            channel_id="UC_tiny",
            name="Orthopraxia",
            subscriber_count=14_000,
            video_count=7,
            published_at=datetime(2024, 1, 1, tzinfo=UTC),
            uploads_playlist_id="UU_tiny",
            trust_state="discovered",
        )
    )
    repo.upsert_channel(
        VideoChannelRecord(
            channel_id="UC_huge",
            name="MegaUnknown",
            subscriber_count=1_500_000,
            video_count=200,
            published_at=datetime(2018, 1, 1, tzinfo=UTC),
            uploads_playlist_id="UU_huge",
            trust_state="discovered",
        )
    )

    def _add_vid(
        vid: str,
        cid: str,
        *,
        craft: float,
        breakout: float,
        mode: str,
        bucket: str,
        topics: tuple[str, ...],
        lang: str = "en",
    ) -> None:
        repo.upsert_video(
            VideoRecord(
                video_id=vid,
                channel_id=cid,
                title=f"Title {vid}",
                url=f"https://www.youtube.com/watch?v={vid}",
                thumbnail_url=None,
                published_at=now[0],
                duration_seconds=1500,
                length_bucket=bucket,
                language=lang,
                views=200_000,
                likes=15_000,
                comments=1_000,
                breakout_ratio=breakout,
                like_ratio=0.075,
                comment_ratio=0.005,
                pre_score=8.0,
                craft_score=craft,
                experience_mode=mode,
                topics=topics,
                slop_flags=(),
                pitch=f"Pitch for {vid}",
                why_notable="Notable craft.",
                discovered_via="reddit:r/mealtimevideos",
                status="scored",
                discovered_at=now[0],
                scored_at=now[0],
            )
        )

    _add_vid(
        "seedVis0001",
        "UC_seed",
        craft=9.5,
        breakout=4.0,
        mode="visual",
        bucket="deep_dive",
        topics=("cybersecurity",),
    )
    _add_vid(
        "gemLis00001",
        "UC_tiny",
        craft=8.8,
        breakout=18.0,
        mode="listening",
        bucket="mealtime",
        topics=("history",),
    )
    _add_vid(
        "gemLis00002",
        "UC_tiny",
        craft=8.2,
        breakout=9.0,
        mode="listening",
        bucket="mealtime",
        topics=("history",),
        lang="ru",
    )
    _add_vid(
        "hugeDisc001",
        "UC_huge",
        craft=9.1,
        breakout=5.0,
        mode="visual",
        bucket="deep_dive",
        topics=("cybersecurity",),
    )

    service = VideoDiscoveryService(
        repository=repo,
        youtube_client=FakePhase3YouTubeClient(videos={}, channels={}),
        llm_client=FakeLLMClient({}),
        clock=lambda: now[0],
        rng=random.Random(1),
    )
    app = create_app()
    app.dependency_overrides[get_video_service] = lambda: service
    app.dependency_overrides[get_settings] = lambda: Settings(db_path=str(db_file))
    client = TestClient(app)

    # /gems returns only non-seed smaller-channel breakouts, ordered by breakout_ratio DESC
    gems = client.get("/api/v1/videos/gems")
    assert gems.status_code == 200
    assert [g["video_id"] for g in gems.json()["items"]] == ["gemLis00001", "gemLis00002"]

    # /pick with experience_mode=listening&length_bucket=mealtime rotates away from recent pick
    pick1 = client.get(
        "/api/v1/videos/pick",
        params={"experience_mode": "listening", "length_bucket": "mealtime"},
    )
    assert pick1.status_code == 200
    first_id = pick1.json()["video_id"]
    assert first_id in {"gemLis00001", "gemLis00002"}

    now[0] += timedelta(minutes=5)
    pick2 = client.get(
        "/api/v1/videos/pick",
        params={"experience_mode": "listening", "length_bucket": "mealtime"},
    )
    assert pick2.status_code == 200
    second_id = pick2.json()["video_id"]
    assert second_id in {"gemLis00001", "gemLis00002"}
    assert second_id != first_id

    # /pick with experience_mode=visual&topic=cybersecurity returns matching visual doc
    vis_pick = client.get(
        "/api/v1/videos/pick",
        params={"experience_mode": "visual", "topic": "cybersecurity"},
    )
    assert vis_pick.status_code == 200
    assert vis_pick.json()["experience_mode"] == "visual"

    # /pick with impossible filter returns 404
    none_pick = client.get("/api/v1/videos/pick", params={"topic": "nonexistent-topic"})
    assert none_pick.status_code == 404
    assert none_pick.json()["error"] == "not_found"
