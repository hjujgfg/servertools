import asyncio
import json
from datetime import UTC, datetime

import pytest

from servertools.core.exceptions import UpstreamError
from servertools.domains.videos.clients import (
    YouTubeChannelMeta,
    YouTubeComment,
    YouTubeVideoMeta,
)
from servertools.domains.videos.scoring import (
    Stage1Candidate,
    check_hard_prefilters,
    classify_length_bucket,
    compute_stage1_metrics,
    judge_video_craft,
    normalize_language,
    parse_craft_judgement,
    select_stage1_survivors,
)


class FakeLLMClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0
        self.prompts: list[str] = []

    async def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
    ) -> str:
        self.calls += 1
        self.prompts.append(user)
        return self._replies.pop(0)


def _sample_video(**overrides: object) -> YouTubeVideoMeta:
    base = dict(
        video_id="vid_break01",
        channel_id="UC_tiny",
        channel_title="Orthopraxia",
        title="How One Firmware Bug Froze a Rail Network",
        description="00:00 Intro\nSources: https://example.org/court-filing.pdf",
        published_at=datetime(2026, 11, 1, 12, 0, tzinfo=UTC),
        duration_seconds=2400,
        thumbnail_url="https://img/thumb.jpg",
        views=360_000,
        likes=29_000,
        comments=2_800,
        default_audio_language="en-US",
        default_language="en",
        embeddable=True,
        live_broadcast_content="none",
        is_live_or_upcoming=False,
    )
    base.update(overrides)
    return YouTubeVideoMeta(**base)  # type: ignore[arg-type]


def _sample_channel(**overrides: object) -> YouTubeChannelMeta:
    base = dict(
        channel_id="UC_tiny",
        name="Orthopraxia",
        subscriber_count=15_000,
        video_count=10,
        published_at=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
        uploads_playlist_id="UU_tiny",
    )
    base.update(overrides)
    return YouTubeChannelMeta(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("seconds", "bucket"),
    [
        (300, "bite"),
        (899, "bite"),
        (900, "mealtime"),
        (2099, "mealtime"),
        (2100, "deep_dive"),
        (4499, "deep_dive"),
        (4500, "feature"),
    ],
)
def test_classify_length_bucket(seconds: int, bucket: str) -> None:
    assert classify_length_bucket(seconds) == bucket


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("en-US", "en"),
        ("ru_RU", "ru"),
        ("UK", "uk"),
        (None, None),
        ("", None),
        ("123", None),
    ],
)
def test_normalize_language(raw: str | None, expected: str | None) -> None:
    assert normalize_language(raw) == expected


def test_stage1_metrics_rewards_breakout_gem_and_penalizes_content_farm() -> None:
    now = datetime(2026, 12, 22, 0, 0, tzinfo=UTC)

    gem_metrics = compute_stage1_metrics(_sample_video(), _sample_channel(), now=now)
    assert gem_metrics.breakout_ratio == pytest.approx(24.0)
    assert gem_metrics.like_ratio == pytest.approx(29_000 / 360_000, rel=1e-4)
    assert gem_metrics.cadence_score == 1.0
    assert gem_metrics.length_bucket == "deep_dive"
    assert gem_metrics.language == "en"
    assert gem_metrics.pre_score >= 8.5

    farm_video = _sample_video(
        video_id="vid_farm001",
        views=50_000,
        likes=800,
        comments=60,
    )
    farm_channel = _sample_channel(
        channel_id="UC_farm",
        subscriber_count=500_000,
        video_count=1500,
        published_at=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
    )
    farm_metrics = compute_stage1_metrics(farm_video, farm_channel, now=now)
    assert farm_metrics.cadence_score == 0.0
    assert farm_metrics.breakout_ratio == pytest.approx(0.1)
    assert farm_metrics.pre_score < 2.0


def test_stage1_metrics_accepts_en_and_ru_equally() -> None:
    now = datetime(2026, 12, 22, 0, 0, tzinfo=UTC)
    en_m = compute_stage1_metrics(
        _sample_video(default_audio_language="en"), _sample_channel(), now=now
    )
    ru_m = compute_stage1_metrics(
        _sample_video(default_audio_language="ru-RU"), _sample_channel(), now=now
    )
    de_m = compute_stage1_metrics(
        _sample_video(default_audio_language="de"), _sample_channel(), now=now
    )
    assert en_m.pre_score == ru_m.pre_score
    assert de_m.pre_score < en_m.pre_score


def test_hard_prefilters() -> None:
    short_live = _sample_video(
        duration_seconds=180,
        is_live_or_upcoming=True,
        embeddable=False,
    )
    reasons = check_hard_prefilters(
        short_live,
        channel_trust_state="blocked",
        min_duration_seconds=600,
        require_embeddable=True,
    )
    assert set(reasons) == {"blocked_channel", "live_stream", "too_short", "not_embeddable"}

    assert check_hard_prefilters(_sample_video(), min_duration_seconds=600) == []


def test_select_stage1_survivors_reserves_breakout_slots() -> None:
    now = datetime(2026, 12, 22, 0, 0, tzinfo=UTC)
    candidates: list[Stage1Candidate] = []
    # 4 high-score seed videos
    for i in range(4):
        v = _sample_video(
            video_id=f"seed_vid_{i:02d}",
            views=1_000_000,
            likes=90_000,
            comments=9000,
        )
        ch = _sample_channel(channel_id=f"UC_seed_{i}", subscriber_count=2_000_000)
        m = compute_stage1_metrics(v, ch, now=now)
        candidates.append(
            Stage1Candidate(video=v, channel=ch, metrics=m, channel_trust_state="seed")
        )

    # 1 small unknown channel with 10x breakout but slightly lower like_ratio
    gem_v = _sample_video(video_id="unknown_gem", views=100_000, likes=3_000, comments=200)
    gem_ch = _sample_channel(channel_id="UC_unk", subscriber_count=10_000)
    gem_m = compute_stage1_metrics(gem_v, gem_ch, now=now)
    candidates.append(
        Stage1Candidate(
            video=gem_v,
            channel=gem_ch,
            metrics=gem_m,
            channel_trust_state="discovered",
        )
    )

    survivors = select_stage1_survivors(candidates, limit=3)
    assert len(survivors) == 3
    assert "unknown_gem" in {s.video.video_id for s in survivors}


def test_parse_craft_judgement_strips_fences_and_normalizes_fields() -> None:
    raw = """```json
    {
      "craft_score": 8.75,
      "slop_flags": ["AI-Voice-Suspected", "not_a_real_flag"],
      "pitch": "An investigative breakdown of an overlooked industrial disaster.",
      "why_notable": "24x breakout ratio; cites original NTSB transcripts.",
      "language": "RU-ru",
      "topics": ["Engineering Disaster", "cybersecurity", "Cybersecurity"],
      "experience_mode": "Visual"
    }
    ```"""
    judgement = parse_craft_judgement(raw, fallback_language="en")
    assert judgement.craft_score == 8.75
    assert judgement.slop_flags == ("ai_voice_suspected",)
    assert judgement.language == "ru"
    assert judgement.topics == ("engineering-disaster", "cybersecurity")
    assert judgement.experience_mode == "visual"


def test_judge_video_craft_retries_once_on_malformed_json() -> None:
    valid_json = json.dumps(
        {
            "craft_score": 9.1,
            "slop_flags": [],
            "pitch": "Two-sentence spoiler-free hook.",
            "why_notable": "24x sub breakout; viewers praise 3D diagrams.",
            "language": "en",
            "topics": ["cybersecurity", "railways"],
            "experience_mode": "visual",
        }
    )
    fake_llm = FakeLLMClient(replies=["Sorry, here is my opinion without json", valid_json])
    video = _sample_video()
    channel = _sample_channel()
    metrics = compute_stage1_metrics(video, channel)
    comments = [YouTubeComment(author="alice", text="Amazing 3D animation!", likes=120)]

    judgement = asyncio.run(judge_video_craft(fake_llm, video, channel, metrics, comments))
    assert fake_llm.calls == 2
    assert judgement.craft_score == 9.1
    assert judgement.experience_mode == "visual"
    assert "Amazing 3D animation!" in fake_llm.prompts[0]


def test_judge_video_craft_fails_after_two_invalid_replies() -> None:
    fake_llm = FakeLLMClient(replies=["not json", "still not json"])
    video = _sample_video()
    channel = _sample_channel()
    metrics = compute_stage1_metrics(video, channel)

    with pytest.raises(UpstreamError, match="invalid craft judgement JSON"):
        asyncio.run(judge_video_craft(fake_llm, video, channel, metrics, []))
    assert fake_llm.calls == 2
