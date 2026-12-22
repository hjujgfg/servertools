from datetime import UTC, datetime
from pathlib import Path

from servertools.domains.videos.repository import (
    FeedQuery,
    SqliteVideoRepository,
    VideoChannelRecord,
    VideoRecord,
)


def _seed_channel(
    repo: SqliteVideoRepository,
    *,
    channel_id: str,
    name: str,
    trust_state: str = "discovered",
    subscribers: int = 10_000,
) -> VideoChannelRecord:
    return repo.upsert_channel(
        VideoChannelRecord(
            channel_id=channel_id,
            name=name,
            subscriber_count=subscribers,
            video_count=20,
            published_at=datetime(2023, 1, 1, tzinfo=UTC),
            uploads_playlist_id=f"UU_{channel_id}",
            trust_state=trust_state,
        )
    )


def _seed_video(
    repo: SqliteVideoRepository,
    *,
    video_id: str,
    channel_id: str,
    craft_score: float = 8.5,
    breakout_ratio: float = 12.0,
    language: str = "en",
    length_bucket: str = "deep_dive",
    experience_mode: str = "visual",
    topics: tuple[str, ...] = ("cybersecurity",),
    status: str = "scored",
) -> VideoRecord:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    return repo.upsert_video(
        VideoRecord(
            video_id=video_id,
            channel_id=channel_id,
            title=f"Video {video_id}",
            url=f"https://www.youtube.com/watch?v={video_id}",
            thumbnail_url=None,
            published_at=now,
            duration_seconds=2400,
            length_bucket=length_bucket,
            language=language,
            views=120_000,
            likes=9_000,
            comments=800,
            breakout_ratio=breakout_ratio,
            like_ratio=0.075,
            comment_ratio=0.0067,
            pre_score=8.2,
            craft_score=craft_score,
            experience_mode=experience_mode,
            topics=topics,
            slop_flags=(),
            pitch="Great spoiler-free hook.",
            why_notable="High breakout and primary sources.",
            discovered_via="manual",
            status=status,
            discovered_at=now,
            scored_at=now,
        )
    )


def test_upsert_channel_preserves_trust_state_and_recomputes_avg(tmp_path: Path) -> None:
    repo = SqliteVideoRepository(tmp_path / "videos.db")
    _seed_channel(repo, channel_id="UC_seed", name="LEMMiNO", trust_state="seed")

    # Refreshing channel metadata with default trust_state='discovered' must NOT overwrite 'seed'
    refreshed = repo.upsert_channel(
        VideoChannelRecord(
            channel_id="UC_seed",
            name="LEMMiNO Updated",
            subscriber_count=5_500_000,
            video_count=45,
            published_at=datetime(2012, 1, 1, tzinfo=UTC),
            uploads_playlist_id="UU_seed",
            trust_state="discovered",
        )
    )
    assert refreshed.trust_state == "seed"
    assert refreshed.name == "LEMMiNO Updated"

    _seed_video(repo, video_id="vid_1", channel_id="UC_seed", craft_score=9.0)
    _seed_video(repo, video_id="vid_2", channel_id="UC_seed", craft_score=8.0)
    avg = repo.recompute_channel_avg_craft_score("UC_seed")
    assert avg == 8.5


def test_list_feed_filters_and_exclusions(tmp_path: Path) -> None:
    repo = SqliteVideoRepository(tmp_path / "videos.db")
    _seed_channel(repo, channel_id="UC_seed", name="SeedCh", trust_state="seed")
    _seed_channel(repo, channel_id="UC_unk", name="GemCh", trust_state="discovered")
    _seed_channel(repo, channel_id="UC_blk", name="SlopCh", trust_state="blocked")

    _seed_video(
        repo,
        video_id="vid_en_vis",
        channel_id="UC_unk",
        craft_score=9.2,
        breakout_ratio=15.0,
        language="en",
        length_bucket="deep_dive",
        experience_mode="visual",
        topics=("cybersecurity", "history"),
    )
    _seed_video(
        repo,
        video_id="vid_ru_lis",
        channel_id="UC_seed",
        craft_score=8.4,
        breakout_ratio=1.5,
        language="ru",
        length_bucket="mealtime",
        experience_mode="listening",
        topics=("true-crime",),
    )
    _seed_video(
        repo,
        video_id="vid_blocked",
        channel_id="UC_blk",
        craft_score=9.9,
    )
    _seed_video(
        repo,
        video_id="vid_rejected",
        channel_id="UC_unk",
        craft_score=2.1,
        status="rejected",
    )

    # Default feed excludes blocked channels and rejected videos, ordered by craft_score DESC
    items, total = repo.list_feed(FeedQuery())
    assert total == 2
    assert [i.video.video_id for i in items] == ["vid_en_vis", "vid_ru_lis"]

    # Topic filter (case-insensitive)
    items, total = repo.list_feed(FeedQuery(topic="CYBERSECURITY"))
    assert total == 1
    assert items[0].video.video_id == "vid_en_vis"

    # Multi-language filter
    items, total = repo.list_feed(FeedQuery(languages=("ru",)))
    assert total == 1
    assert items[0].video.video_id == "vid_ru_lis"

    # Experience mode + length bucket + unknown_channels_only + min_breakout_ratio
    items, total = repo.list_feed(
        FeedQuery(
            experience_mode="visual",
            length_bucket="deep_dive",
            unknown_channels_only=True,
            min_breakout_ratio=10.0,
            min_craft_score=9.0,
        )
    )
    assert total == 1
    assert items[0].video.video_id == "vid_en_vis"

    # Saved stays in unwatched_only feed; watched hides it unless unwatched_only=False
    repo.set_feedback(video_id="vid_en_vis", state="saved")
    items, total = repo.list_feed(FeedQuery(unwatched_only=True))
    assert total == 2

    repo.set_feedback(video_id="vid_en_vis", state="watched")
    items, total = repo.list_feed(FeedQuery(unwatched_only=True))
    assert [i.video.video_id for i in items] == ["vid_ru_lis"]

    items_all, total_all = repo.list_feed(FeedQuery(unwatched_only=False))
    assert total_all == 2
    assert items_all[0].feedback is not None
    assert items_all[0].feedback.state == "watched"


def test_seed_default_sources_is_idempotent_and_prunes_legacy_subreddits(tmp_path: Path) -> None:
    db_file = tmp_path / "videos.db"
    repo = SqliteVideoRepository(db_file)
    # Insert a legacy subreddit row and re-initialize repository -> should be pruned cleanly
    repo.add_source(kind="subreddit", value="mealtimevideos")
    repo2 = SqliteVideoRepository(db_file)
    assert repo2.list_sources() == []

    first = repo2.seed_default_sources()
    second = repo2.seed_default_sources()
    assert first > 0
    assert second == 0
    sources = repo2.list_sources(enabled_only=True)
    assert len(sources) == first
    assert any(s.kind == "lemmy" and s.value == "mealtimevideos@lemmy.world" for s in sources)
    assert any(s.kind == "lobsters" and s.value == "5" for s in sources)
    assert sum(1 for s in sources if s.kind == "seed_channel") >= 10
