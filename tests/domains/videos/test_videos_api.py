import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from servertools.core.config import Settings, get_settings
from servertools.domains.videos.clients import (
    YouTubeChannelMeta,
    YouTubeComment,
    YouTubeVideoMeta,
)
from servertools.domains.videos.repository import SqliteVideoRepository
from servertools.domains.videos.router import get_video_service
from servertools.domains.videos.service import VideoDiscoveryService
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
        self.video_fetches = 0

    async def get_videos(self, video_ids: Sequence[str]) -> list[YouTubeVideoMeta]:
        self.video_fetches += 1
        return [self._videos[vid] for vid in video_ids if vid in self._videos]

    async def get_channels(self, channel_ids: Sequence[str]) -> list[YouTubeChannelMeta]:
        return [self._channels[cid] for cid in channel_ids if cid in self._channels]

    async def get_top_comments(
        self, video_id: str, *, max_results: int = 20
    ) -> list[YouTubeComment]:
        return self._comments.get(video_id, [])[:max_results]


class FakeLLMClient:
    def __init__(self, responses: dict[str, dict[str, object]]) -> None:
        self._responses = responses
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
        for title_substr, payload in self._responses.items():
            if title_substr in user:
                return json.dumps(payload)
        raise AssertionError(f"Unexpected LLM prompt: {user[:120]}")


def _build_test_harness(
    tmp_path: Path,
) -> tuple[TestClient, FakeYouTubeClient, FakeLLMClient, SqliteVideoRepository]:
    now = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
    videos = {
        "gem12345678": YouTubeVideoMeta(
            video_id="gem12345678",
            channel_id="UC_gem",
            channel_title="Orthopraxia",
            title="Inside the Submarine Cable Mystery",
            description="00:00 Intro\nPrimary maritime logs cited.",
            published_at=datetime(2026, 12, 1, 10, 0, tzinfo=UTC),
            duration_seconds=2600,
            thumbnail_url="https://img/gem.jpg",
            views=320_000,
            likes=26_000,
            comments=2_100,
            default_audio_language="en",
        ),
        "slp12345678": YouTubeVideoMeta(
            video_id="slp12345678",
            channel_id="UC_slop",
            channel_title="DailyFactsAI",
            title="10 Crazy Facts You Won't Believe",
            description="Like and subscribe!",
            published_at=datetime(2026, 12, 10, 10, 0, tzinfo=UTC),
            duration_seconds=950,
            thumbnail_url="https://img/slop1.jpg",
            views=80_000,
            likes=1_100,
            comments=200,
            default_audio_language="en",
        ),
        "slp22345678": YouTubeVideoMeta(
            video_id="slp22345678",
            channel_id="UC_slop",
            channel_title="DailyFactsAI",
            title="Another Borderline Documentary",
            description="Summary of events.",
            published_at=datetime(2026, 12, 12, 10, 0, tzinfo=UTC),
            duration_seconds=1200,
            thumbnail_url="https://img/slop2.jpg",
            views=90_000,
            likes=3_000,
            comments=300,
            default_audio_language="ru",
        ),
        "slp32345678": YouTubeVideoMeta(
            video_id="slp32345678",
            channel_id="UC_slop",
            channel_title="DailyFactsAI",
            title="Third Borderline Documentary",
            description="More summary.",
            published_at=datetime(2026, 12, 15, 10, 0, tzinfo=UTC),
            duration_seconds=1250,
            thumbnail_url="https://img/slop3.jpg",
            views=95_000,
            likes=3_500,
            comments=350,
            default_audio_language="ru",
        ),
    }
    channels = {
        "UC_gem": YouTubeChannelMeta(
            channel_id="UC_gem",
            name="Orthopraxia",
            subscriber_count=16_000,
            video_count=8,
            published_at=datetime(2024, 6, 1, tzinfo=UTC),
            uploads_playlist_id="UU_gem",
        ),
        "UC_slop": YouTubeChannelMeta(
            channel_id="UC_slop",
            name="DailyFactsAI",
            subscriber_count=400_000,
            video_count=900,
            published_at=datetime(2024, 1, 1, tzinfo=UTC),
            uploads_playlist_id="UU_slop",
        ),
    }
    comments = {
        "gem12345678": [
            YouTubeComment(author="nora", text="Best 3D ocean maps on YouTube", likes=510)
        ],
        "slp12345678": [
            YouTubeComment(author="bob", text="Obviously AI voice reading Wikipedia", likes=95)
        ],
    }
    llm_responses: dict[str, dict[str, object]] = {
        "Submarine Cable": {
            "craft_score": 9.0,
            "slop_flags": [],
            "pitch": "A deep-sea forensic investigation into a severed telecom trunk.",
            "why_notable": "20x sub breakout; cites maritime logs and praised for 3D maps.",
            "language": "en",
            "topics": ["geopolitics", "engineering"],
            "experience_mode": "visual",
        },
        "10 Crazy Facts": {
            "craft_score": 2.2,
            "slop_flags": ["ai_voice_suspected", "wiki_paraphrase", "listicle_filler"],
            "pitch": "A recycled listicle narrated with an AI voice.",
            "why_notable": "Comments immediately call out AI narration and Wikipedia copy.",
            "language": "en",
            "topics": ["trivia"],
            "experience_mode": "listening",
        },
        "Another Borderline": {
            "craft_score": 6.2,
            "slop_flags": [],
            "pitch": "An overview of a historical event.",
            "why_notable": "Decent pacing though light on primary sources.",
            "language": "ru",
            "topics": ["history"],
            "experience_mode": "listening",
        },
        "Third Borderline": {
            "craft_score": 6.4,
            "slop_flags": [],
            "pitch": "Another narrative overview.",
            "why_notable": "Audio-friendly narration.",
            "language": "ru",
            "topics": ["history"],
            "experience_mode": "listening",
        },
    }

    db_file = tmp_path / "videos_api.db"
    repo = SqliteVideoRepository(db_file)
    yt = FakeYouTubeClient(videos, channels, comments)
    llm = FakeLLMClient(llm_responses)
    service = VideoDiscoveryService(
        repository=repo,
        youtube_client=yt,
        llm_client=llm,
        clock=lambda: now,
    )

    app = create_app()
    app.dependency_overrides[get_video_service] = lambda: service
    app.dependency_overrides[get_settings] = lambda: Settings(db_path=str(db_file))
    return TestClient(app), yt, llm, repo


def test_inspect_caches_and_supports_force_rescore(tmp_path: Path) -> None:
    client, yt, llm, _ = _build_test_harness(tmp_path)

    resp1 = client.post(
        "/api/v1/videos/inspect",
        json={"url_or_id": "https://youtu.be/gem12345678"},
    )
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["video_id"] == "gem12345678"
    assert body1["status"] == "scored"
    assert body1["craft_score"] == 9.0
    assert body1["breakout_ratio"] == 20.0
    assert body1["length_bucket"] == "deep_dive"
    assert body1["experience_mode"] == "visual"
    assert body1["channel"]["avg_craft_score"] == 9.0
    assert yt.video_fetches == 1
    assert llm.calls == 1

    # Second inspect returns cached record (0 extra upstream calls)
    resp2 = client.post("/api/v1/videos/inspect", json={"url_or_id": "gem12345678"})
    assert resp2.status_code == 200
    assert yt.video_fetches == 1
    assert llm.calls == 1

    # force_rescore triggers fresh fetch & judgement
    resp3 = client.post(
        "/api/v1/videos/inspect",
        json={"url_or_id": "gem12345678", "force_rescore": True},
    )
    assert resp3.status_code == 200
    assert yt.video_fetches == 2
    assert llm.calls == 2


def test_inspect_rejects_obvious_slop_from_feed_and_handles_missing_video(tmp_path: Path) -> None:
    client, _, _, _ = _build_test_harness(tmp_path)

    slop_resp = client.post("/api/v1/videos/inspect", json={"url_or_id": "slp12345678"})
    assert slop_resp.status_code == 200
    assert slop_resp.json()["status"] == "rejected"
    assert "ai_voice_suspected" in slop_resp.json()["slop_flags"]

    feed = client.get("/api/v1/videos/feed")
    assert feed.status_code == 200
    assert feed.json()["total"] == 0

    missing = client.post("/api/v1/videos/inspect", json={"url_or_id": "missing1234"})
    assert missing.status_code == 404
    assert missing.json()["error"] == "not_found"

    invalid = client.post("/api/v1/videos/inspect", json={"url_or_id": "not-a-youtube-url"})
    assert invalid.status_code == 400
    assert invalid.json()["error"] == "domain_error"


def test_feedback_endpoint_auto_blocks_repeated_slop_channel(tmp_path: Path) -> None:
    client, _, _, _ = _build_test_harness(tmp_path)

    client.post("/api/v1/videos/inspect", json={"url_or_id": "gem12345678"})
    client.post("/api/v1/videos/inspect", json={"url_or_id": "slp22345678"})
    client.post("/api/v1/videos/inspect", json={"url_or_id": "slp32345678"})

    # All 3 scored videos initially appear in feed
    feed_before = client.get("/api/v1/videos/feed", params={"language": "en,ru"})
    assert feed_before.status_code == 200
    assert feed_before.json()["total"] == 3

    # First slop report does NOT auto-block channel yet
    fb1 = client.post(
        "/api/v1/videos/slp22345678/feedback",
        json={"state": "slop", "note": "AI narration"},
    )
    assert fb1.status_code == 200
    assert fb1.json()["channel_auto_blocked"] is False
    assert fb1.json()["channel_trust_state"] == "discovered"

    # Second slop report on same channel auto-blocks UC_slop
    fb2 = client.post(
        "/api/v1/videos/slp32345678/feedback",
        json={"state": "slop"},
    )
    assert fb2.status_code == 200
    assert fb2.json()["channel_auto_blocked"] is True
    assert fb2.json()["channel_trust_state"] == "blocked"

    # Even with unwatched_only=false, blocked channel videos are excluded from feed
    feed_after = client.get("/api/v1/videos/feed", params={"unwatched_only": "false"})
    assert feed_after.status_code == 200
    assert [item["video_id"] for item in feed_after.json()["items"]] == ["gem12345678"]

    # Unknown video returns 404
    missing_fb = client.post(
        "/api/v1/videos/unknown1234/feedback",
        json={"state": "watched"},
    )
    assert missing_fb.status_code == 404
