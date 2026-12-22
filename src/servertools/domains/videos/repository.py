import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from servertools.core.db import sqlite_connection

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS video_channels (
    channel_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    subscriber_count INTEGER,
    video_count INTEGER,
    published_at TEXT,
    uploads_playlist_id TEXT,
    trust_state TEXT NOT NULL DEFAULT 'discovered',
    avg_craft_score REAL,
    last_fetched_at TEXT
);

CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL REFERENCES video_channels(channel_id),
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    thumbnail_url TEXT,
    published_at TEXT NOT NULL,
    duration_seconds INTEGER NOT NULL,
    length_bucket TEXT NOT NULL,
    language TEXT,
    views INTEGER NOT NULL,
    likes INTEGER NOT NULL,
    comments INTEGER NOT NULL,
    breakout_ratio REAL,
    like_ratio REAL,
    comment_ratio REAL,
    pre_score REAL NOT NULL,
    craft_score REAL,
    experience_mode TEXT,
    topics_json TEXT,
    slop_flags_json TEXT,
    pitch TEXT,
    why_notable TEXT,
    discovered_via TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'candidate',
    discovered_at TEXT NOT NULL,
    scored_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_videos_status_craft_score
    ON videos(status, craft_score DESC);
CREATE INDEX IF NOT EXISTS idx_videos_mode_length
    ON videos(experience_mode, length_bucket);
CREATE INDEX IF NOT EXISTS idx_videos_breakout
    ON videos(breakout_ratio DESC);
CREATE INDEX IF NOT EXISTS idx_videos_discovered_at
    ON videos(discovered_at DESC);

CREATE TABLE IF NOT EXISTS video_feedback (
    video_id TEXT PRIMARY KEY REFERENCES videos(video_id),
    state TEXT NOT NULL,
    note TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS discovery_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_polled_at TEXT,
    UNIQUE(kind, value COLLATE NOCASE)
);

CREATE TABLE IF NOT EXISTS discovery_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    candidates_found INTEGER DEFAULT 0,
    videos_scored INTEGER DEFAULT 0,
    youtube_quota_used INTEGER DEFAULT 0,
    error TEXT
);

CREATE TABLE IF NOT EXISTS discovery_hops (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    source_video_id TEXT,
    discovered_via TEXT NOT NULL,
    processed_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(kind, value COLLATE NOCASE)
);
CREATE INDEX IF NOT EXISTS idx_discovery_hops_pending
    ON discovery_hops(processed_at, id ASC);

CREATE TABLE IF NOT EXISTS video_picks (
    video_id TEXT PRIMARY KEY REFERENCES videos(video_id),
    picked_at TEXT NOT NULL,
    pick_count INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_video_picks_picked_at
    ON video_picks(picked_at DESC);

DELETE FROM discovery_sources WHERE kind = 'subreddit';
"""

DEFAULT_DISCOVERY_SOURCES: tuple[tuple[str, str], ...] = (
    ("lemmy", "mealtimevideos@lemmy.world"),
    ("lemmy", "documentaries@lemmy.world"),
    ("lemmy", "videoessays@lemmy.world"),
    ("lemmy", "videos@lemmy.world"),
    ("lemmy", "cybersecurity@lemmy.world"),
    ("lobsters", "5"),
    ("hn", "30"),
    ("seed_channel", "UCRcgy6GzDeccI7dkbbBna3Q"),  # LEMMiNO
    ("seed_channel", "UCODHrzPMGbNv67e84WDZhQQ"),  # fern
    ("seed_channel", "UCNXvmGafmrtJ7VPSqjRRbwg"),  # Scary Interesting
    ("seed_channel", "UCCsREoj8rSRkEvxWqxr74rQ"),  # Cybernews
    ("seed_channel", "UC9PIn6-XuRKZ5HmYeu46AIw"),  # Barely Sociable
    ("seed_channel", "UCSPLhwvj0gBufjDRzSQb3GQ"),  # BobbyBroccoli
    ("seed_channel", "UCMOqf8ab-42UUQIdVoKwjlQ"),  # Practical Engineering
    ("seed_channel", "UCtYKe7-XbaDjpUwcU5x0bLg"),  # neo
    ("seed_channel", "UCpFFItkfZz1qz5PpHpqzYBw"),  # Nexpo
    ("seed_channel", "UClcE-kVhqyiHCcjYwcpfj9w"),  # LiveOverflow
    ("seed_channel", "UCyjf5CxCNEc9ALYlalBiKDQ"),  # GEO (ru)
    ("search_query", "cybersecurity documentary investigation"),
    ("search_query", "engineering disaster deep dive"),
    ("search_query", "internet mystery documentary"),
    ("search_query", "obscure history documentary"),
    ("search_query", "документальное расследование"),
)


@dataclass(frozen=True)
class VideoChannelRecord:
    channel_id: str
    name: str
    subscriber_count: int | None
    video_count: int | None
    published_at: datetime | None
    uploads_playlist_id: str | None
    trust_state: str = "discovered"
    avg_craft_score: float | None = None
    last_fetched_at: datetime | None = None


@dataclass(frozen=True)
class VideoRecord:
    video_id: str
    channel_id: str
    title: str
    url: str
    thumbnail_url: str | None
    published_at: datetime
    duration_seconds: int
    length_bucket: str
    language: str | None
    views: int
    likes: int
    comments: int
    breakout_ratio: float | None
    like_ratio: float | None
    comment_ratio: float | None
    pre_score: float
    craft_score: float | None
    experience_mode: str | None
    topics: tuple[str, ...]
    slop_flags: tuple[str, ...]
    pitch: str | None
    why_notable: str | None
    discovered_via: str
    status: str
    discovered_at: datetime
    scored_at: datetime | None = None


@dataclass(frozen=True)
class VideoFeedbackRecord:
    video_id: str
    state: str
    note: str | None
    updated_at: datetime


@dataclass(frozen=True)
class VideoWithContext:
    video: VideoRecord
    channel: VideoChannelRecord
    feedback: VideoFeedbackRecord | None = None


@dataclass(frozen=True)
class DiscoverySourceRecord:
    id: int
    kind: str
    value: str
    enabled: bool
    last_polled_at: datetime | None


@dataclass(frozen=True)
class DiscoveryRunRecord:
    id: int
    started_at: datetime
    finished_at: datetime | None
    candidates_found: int
    videos_scored: int
    youtube_quota_used: int
    error: str | None


@dataclass(frozen=True)
class DiscoveryHopRecord:
    id: int
    kind: str
    value: str
    source_video_id: str | None
    discovered_via: str
    processed_at: datetime | None
    created_at: datetime


@dataclass(frozen=True)
class FeedQuery:
    topic: str | None = None
    languages: tuple[str, ...] = ()
    length_bucket: str | None = None
    experience_mode: str | None = None
    min_craft_score: float | None = None
    min_breakout_ratio: float | None = None
    max_subscribers: int | None = None
    unwatched_only: bool = True
    unknown_channels_only: bool = False
    order_by: str = "craft"
    limit: int = 20
    offset: int = 0


@dataclass(frozen=True)
class VideoStatsSnapshot:
    quota_used_today: int
    videos_scored_today: int
    total_scored_videos: int
    total_rejected_videos: int
    total_channels: int
    blocked_channels: int
    top_topics: tuple[tuple[str, int], ...]
    last_run: DiscoveryRunRecord | None


class VideoRepository(Protocol):
    def upsert_channel(self, channel: VideoChannelRecord) -> VideoChannelRecord: ...

    def get_channel(self, channel_id: str) -> VideoChannelRecord | None: ...

    def update_channel_trust_state(self, channel_id: str, trust_state: str) -> None: ...

    def recompute_channel_avg_craft_score(self, channel_id: str) -> float | None: ...

    def upsert_video(self, video: VideoRecord) -> VideoRecord: ...

    def get_video(self, video_id: str) -> VideoWithContext | None: ...

    def get_existing_video_ids(self, video_ids: Sequence[str]) -> set[str]: ...

    def list_unscored_candidates(
        self,
        *,
        limit: int = 25,
        exclude_video_ids: Sequence[str] = (),
        breakout_threshold: float = 3.0,
    ) -> list[VideoWithContext]: ...

    def update_video_status(self, video_id: str, status: str) -> None: ...

    def list_feed(self, query: FeedQuery) -> tuple[list[VideoWithContext], int]: ...

    def list_pick_candidates(
        self,
        query: FeedQuery,
        *,
        avoid_picked_since: datetime | None = None,
        pool_limit: int = 10,
    ) -> list[VideoWithContext]: ...

    def record_pick(self, video_id: str, *, picked_at: datetime) -> None: ...

    def set_feedback(
        self,
        *,
        video_id: str,
        state: str,
        note: str | None = None,
        updated_at: datetime | None = None,
    ) -> VideoFeedbackRecord: ...

    def count_channel_feedback(self, channel_id: str, state: str) -> int: ...

    def seed_default_sources(
        self, sources: Sequence[tuple[str, str]] = DEFAULT_DISCOVERY_SOURCES
    ) -> int: ...

    def list_sources(self, *, enabled_only: bool = False) -> list[DiscoverySourceRecord]: ...

    def list_sources_for_rotation(
        self, *, kind: str, limit: int
    ) -> list[DiscoverySourceRecord]: ...

    def add_source(
        self, *, kind: str, value: str, enabled: bool = True
    ) -> tuple[DiscoverySourceRecord, bool]: ...

    def delete_source(self, source_id: int) -> bool: ...

    def mark_source_polled(self, source_id: int, polled_at: datetime) -> None: ...

    def enqueue_hop(
        self,
        *,
        kind: str,
        value: str,
        discovered_via: str,
        source_video_id: str | None = None,
        created_at: datetime | None = None,
    ) -> bool: ...

    def list_pending_hops(self, *, limit: int = 25) -> list[DiscoveryHopRecord]: ...

    def mark_hop_processed(self, hop_id: int, *, processed_at: datetime) -> None: ...

    def start_discovery_run(self, started_at: datetime) -> int: ...

    def finish_discovery_run(
        self,
        run_id: int,
        *,
        finished_at: datetime,
        candidates_found: int,
        videos_scored: int,
        youtube_quota_used: int,
        error: str | None = None,
    ) -> DiscoveryRunRecord: ...

    def get_quota_used_since(self, since: datetime) -> int: ...

    def get_videos_scored_since(self, since: datetime) -> int: ...

    def get_stats(self, *, today_start: datetime) -> VideoStatsSnapshot: ...


def _to_utc_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return utc_dt.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def _parse_json_str_tuple(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except ValueError:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed if item is not None)


def _row_to_channel(row: sqlite3.Row, prefix: str = "") -> VideoChannelRecord:
    return VideoChannelRecord(
        channel_id=str(row[f"{prefix}channel_id"]),
        name=str(row[f"{prefix}name"]),
        subscriber_count=(
            int(row[f"{prefix}subscriber_count"])
            if row[f"{prefix}subscriber_count"] is not None
            else None
        ),
        video_count=(
            int(row[f"{prefix}video_count"]) if row[f"{prefix}video_count"] is not None else None
        ),
        published_at=_parse_utc_iso(row[f"{prefix}published_at"]),
        uploads_playlist_id=(
            str(row[f"{prefix}uploads_playlist_id"])
            if row[f"{prefix}uploads_playlist_id"] is not None
            else None
        ),
        trust_state=str(row[f"{prefix}trust_state"]),
        avg_craft_score=(
            float(row[f"{prefix}avg_craft_score"])
            if row[f"{prefix}avg_craft_score"] is not None
            else None
        ),
        last_fetched_at=_parse_utc_iso(row[f"{prefix}last_fetched_at"]),
    )


def _row_to_video_with_context(row: sqlite3.Row) -> VideoWithContext:
    video = VideoRecord(
        video_id=str(row["video_id"]),
        channel_id=str(row["channel_id"]),
        title=str(row["title"]),
        url=str(row["url"]),
        thumbnail_url=str(row["thumbnail_url"]) if row["thumbnail_url"] is not None else None,
        published_at=_parse_utc_iso(str(row["published_at"])) or datetime.now(UTC),
        duration_seconds=int(row["duration_seconds"]),
        length_bucket=str(row["length_bucket"]),
        language=str(row["language"]) if row["language"] is not None else None,
        views=int(row["views"]),
        likes=int(row["likes"]),
        comments=int(row["comments"]),
        breakout_ratio=(
            float(row["breakout_ratio"]) if row["breakout_ratio"] is not None else None
        ),
        like_ratio=float(row["like_ratio"]) if row["like_ratio"] is not None else None,
        comment_ratio=float(row["comment_ratio"]) if row["comment_ratio"] is not None else None,
        pre_score=float(row["pre_score"]),
        craft_score=float(row["craft_score"]) if row["craft_score"] is not None else None,
        experience_mode=(
            str(row["experience_mode"]) if row["experience_mode"] is not None else None
        ),
        topics=_parse_json_str_tuple(row["topics_json"]),
        slop_flags=_parse_json_str_tuple(row["slop_flags_json"]),
        pitch=str(row["pitch"]) if row["pitch"] is not None else None,
        why_notable=str(row["why_notable"]) if row["why_notable"] is not None else None,
        discovered_via=str(row["discovered_via"]),
        status=str(row["status"]),
        discovered_at=_parse_utc_iso(str(row["discovered_at"])) or datetime.now(UTC),
        scored_at=_parse_utc_iso(row["scored_at"]),
    )
    channel = _row_to_channel(row, prefix="ch_")
    feedback: VideoFeedbackRecord | None = None
    if row["fb_state"] is not None:
        feedback = VideoFeedbackRecord(
            video_id=video.video_id,
            state=str(row["fb_state"]),
            note=str(row["fb_note"]) if row["fb_note"] is not None else None,
            updated_at=_parse_utc_iso(str(row["fb_updated_at"])) or datetime.now(UTC),
        )
    return VideoWithContext(video=video, channel=channel, feedback=feedback)


_VIDEO_CONTEXT_SELECT = """
SELECT
    v.video_id,
    v.channel_id,
    v.title,
    v.url,
    v.thumbnail_url,
    v.published_at,
    v.duration_seconds,
    v.length_bucket,
    v.language,
    v.views,
    v.likes,
    v.comments,
    v.breakout_ratio,
    v.like_ratio,
    v.comment_ratio,
    v.pre_score,
    v.craft_score,
    v.experience_mode,
    v.topics_json,
    v.slop_flags_json,
    v.pitch,
    v.why_notable,
    v.discovered_via,
    v.status,
    v.discovered_at,
    v.scored_at,
    c.channel_id AS ch_channel_id,
    c.name AS ch_name,
    c.subscriber_count AS ch_subscriber_count,
    c.video_count AS ch_video_count,
    c.published_at AS ch_published_at,
    c.uploads_playlist_id AS ch_uploads_playlist_id,
    c.trust_state AS ch_trust_state,
    c.avg_craft_score AS ch_avg_craft_score,
    c.last_fetched_at AS ch_last_fetched_at,
    f.state AS fb_state,
    f.note AS fb_note,
    f.updated_at AS fb_updated_at
FROM videos v
JOIN video_channels c ON c.channel_id = v.channel_id
LEFT JOIN video_feedback f ON f.video_id = v.video_id
"""


class SqliteVideoRepository:
    """SQLite-backed persistence for the anti-slop YouTube discovery domain."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.executescript(_SCHEMA_SQL)

    def upsert_channel(self, channel: VideoChannelRecord) -> VideoChannelRecord:
        """Insert or refresh channel metadata while preserving existing trust_state."""
        published_iso = _to_utc_iso(channel.published_at)
        fetched_iso = _to_utc_iso(channel.last_fetched_at or datetime.now(UTC))

        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO video_channels (
                    channel_id,
                    name,
                    subscriber_count,
                    video_count,
                    published_at,
                    uploads_playlist_id,
                    trust_state,
                    avg_craft_score,
                    last_fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET
                    name = excluded.name,
                    subscriber_count = COALESCE(
                        excluded.subscriber_count, video_channels.subscriber_count
                    ),
                    video_count = COALESCE(excluded.video_count, video_channels.video_count),
                    published_at = COALESCE(excluded.published_at, video_channels.published_at),
                    uploads_playlist_id = COALESCE(
                        excluded.uploads_playlist_id, video_channels.uploads_playlist_id
                    ),
                    last_fetched_at = excluded.last_fetched_at
                """,
                (
                    channel.channel_id,
                    channel.name,
                    channel.subscriber_count,
                    channel.video_count,
                    published_iso,
                    channel.uploads_playlist_id,
                    channel.trust_state,
                    channel.avg_craft_score,
                    fetched_iso,
                ),
            )
            row = conn.execute(
                """
                SELECT
                    channel_id,
                    name,
                    subscriber_count,
                    video_count,
                    published_at,
                    uploads_playlist_id,
                    trust_state,
                    avg_craft_score,
                    last_fetched_at
                FROM video_channels
                WHERE channel_id = ?
                """,
                (channel.channel_id,),
            ).fetchone()

        return _row_to_channel(row)

    def get_channel(self, channel_id: str) -> VideoChannelRecord | None:
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    channel_id,
                    name,
                    subscriber_count,
                    video_count,
                    published_at,
                    uploads_playlist_id,
                    trust_state,
                    avg_craft_score,
                    last_fetched_at
                FROM video_channels
                WHERE channel_id = ?
                """,
                (channel_id,),
            ).fetchone()
        return _row_to_channel(row) if row is not None else None

    def update_channel_trust_state(self, channel_id: str, trust_state: str) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                "UPDATE video_channels SET trust_state = ? WHERE channel_id = ?",
                (trust_state, channel_id),
            )

    def recompute_channel_avg_craft_score(self, channel_id: str) -> float | None:
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT AVG(craft_score) AS avg_score
                FROM videos
                WHERE channel_id = ? AND craft_score IS NOT NULL
                """,
                (channel_id,),
            ).fetchone()
            avg_score = (
                round(float(row["avg_score"]), 3)
                if row is not None and row["avg_score"] is not None
                else None
            )
            conn.execute(
                "UPDATE video_channels SET avg_craft_score = ? WHERE channel_id = ?",
                (avg_score, channel_id),
            )
        return avg_score

    def upsert_video(self, video: VideoRecord) -> VideoRecord:
        topics_json = json.dumps(list(video.topics))
        slop_flags_json = json.dumps(list(video.slop_flags))
        published_iso = _to_utc_iso(video.published_at)
        discovered_iso = _to_utc_iso(video.discovered_at)
        scored_iso = _to_utc_iso(video.scored_at)

        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO videos (
                    video_id,
                    channel_id,
                    title,
                    url,
                    thumbnail_url,
                    published_at,
                    duration_seconds,
                    length_bucket,
                    language,
                    views,
                    likes,
                    comments,
                    breakout_ratio,
                    like_ratio,
                    comment_ratio,
                    pre_score,
                    craft_score,
                    experience_mode,
                    topics_json,
                    slop_flags_json,
                    pitch,
                    why_notable,
                    discovered_via,
                    status,
                    discovered_at,
                    scored_at
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(video_id) DO UPDATE SET
                    channel_id = excluded.channel_id,
                    title = excluded.title,
                    url = excluded.url,
                    thumbnail_url = excluded.thumbnail_url,
                    published_at = excluded.published_at,
                    duration_seconds = excluded.duration_seconds,
                    length_bucket = excluded.length_bucket,
                    language = excluded.language,
                    views = excluded.views,
                    likes = excluded.likes,
                    comments = excluded.comments,
                    breakout_ratio = excluded.breakout_ratio,
                    like_ratio = excluded.like_ratio,
                    comment_ratio = excluded.comment_ratio,
                    pre_score = excluded.pre_score,
                    craft_score = excluded.craft_score,
                    experience_mode = excluded.experience_mode,
                    topics_json = excluded.topics_json,
                    slop_flags_json = excluded.slop_flags_json,
                    pitch = excluded.pitch,
                    why_notable = excluded.why_notable,
                    status = excluded.status,
                    scored_at = excluded.scored_at
                """,
                (
                    video.video_id,
                    video.channel_id,
                    video.title,
                    video.url,
                    video.thumbnail_url,
                    published_iso,
                    video.duration_seconds,
                    video.length_bucket,
                    video.language,
                    video.views,
                    video.likes,
                    video.comments,
                    video.breakout_ratio,
                    video.like_ratio,
                    video.comment_ratio,
                    video.pre_score,
                    video.craft_score,
                    video.experience_mode,
                    topics_json,
                    slop_flags_json,
                    video.pitch,
                    video.why_notable,
                    video.discovered_via,
                    video.status,
                    discovered_iso,
                    scored_iso,
                ),
            )
        return video

    def get_video(self, video_id: str) -> VideoWithContext | None:
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                f"{_VIDEO_CONTEXT_SELECT} WHERE v.video_id = ?",
                (video_id,),
            ).fetchone()
        return _row_to_video_with_context(row) if row is not None else None

    @staticmethod
    def _build_feed_where(query: FeedQuery) -> tuple[str, list[object]]:
        where_clauses = ["v.status = 'scored'", "c.trust_state != 'blocked'"]
        params: list[object] = []

        if query.topic:
            where_clauses.append(
                "EXISTS (SELECT 1 FROM json_each(COALESCE(v.topics_json, '[]')) "
                "WHERE lower(value) = lower(?))"
            )
            params.append(query.topic.strip())

        if query.languages:
            clean_langs = [lang.strip().lower() for lang in query.languages if lang.strip()]
            if clean_langs:
                placeholders = ", ".join("?" for _ in clean_langs)
                where_clauses.append(f"lower(v.language) IN ({placeholders})")
                params.extend(clean_langs)

        if query.length_bucket:
            where_clauses.append("v.length_bucket = ?")
            params.append(query.length_bucket)

        if query.experience_mode:
            where_clauses.append("v.experience_mode = ?")
            params.append(query.experience_mode)

        if query.min_craft_score is not None:
            where_clauses.append("v.craft_score >= ?")
            params.append(query.min_craft_score)

        if query.min_breakout_ratio is not None:
            where_clauses.append("v.breakout_ratio >= ?")
            params.append(query.min_breakout_ratio)

        if query.max_subscribers is not None:
            where_clauses.append(
                "(c.subscriber_count IS NULL OR c.subscriber_count <= ?)"
            )
            params.append(query.max_subscribers)

        if query.unwatched_only:
            where_clauses.append(
                "(f.state IS NULL OR f.state NOT IN ('watched', 'loved', 'slop', 'dismissed'))"
            )

        if query.unknown_channels_only:
            where_clauses.append("c.trust_state = 'discovered'")

        return " AND ".join(where_clauses), params

    def list_feed(self, query: FeedQuery) -> tuple[list[VideoWithContext], int]:
        where_sql, params = self._build_feed_where(query)
        order_sql = (
            "COALESCE(v.breakout_ratio, 0.0) DESC, "
            "COALESCE(v.craft_score, -1.0) DESC, v.published_at DESC"
            if query.order_by == "breakout"
            else (
                "COALESCE(v.craft_score, -1.0) DESC, "
                "COALESCE(v.breakout_ratio, 0.0) DESC, v.published_at DESC"
            )
        )

        with sqlite_connection(self._db_path) as conn:
            total_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM videos v
                JOIN video_channels c ON c.channel_id = v.channel_id
                LEFT JOIN video_feedback f ON f.video_id = v.video_id
                WHERE {where_sql}
                """,
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row is not None else 0

            rows = conn.execute(
                f"""
                {_VIDEO_CONTEXT_SELECT}
                WHERE {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*params, query.limit, query.offset],
            ).fetchall()

        return [_row_to_video_with_context(row) for row in rows], total

    def list_pick_candidates(
        self,
        query: FeedQuery,
        *,
        avoid_picked_since: datetime | None = None,
        pool_limit: int = 10,
    ) -> list[VideoWithContext]:
        where_sql, params = self._build_feed_where(query)
        cutoff_iso = _to_utc_iso(avoid_picked_since)

        with sqlite_connection(self._db_path) as conn:
            if cutoff_iso is not None:
                fresh_rows = conn.execute(
                    f"""
                    {_VIDEO_CONTEXT_SELECT}
                    LEFT JOIN video_picks p ON p.video_id = v.video_id
                    WHERE {where_sql}
                      AND (p.picked_at IS NULL OR p.picked_at < ?)
                    ORDER BY
                        CASE WHEN p.picked_at IS NULL THEN 0 ELSE 1 END ASC,
                        COALESCE(v.craft_score, -1.0) DESC,
                        COALESCE(v.breakout_ratio, 0.0) DESC,
                        v.published_at DESC
                    LIMIT ?
                    """,
                    [*params, cutoff_iso, pool_limit],
                ).fetchall()
                if fresh_rows:
                    return [_row_to_video_with_context(row) for row in fresh_rows]

            rows = conn.execute(
                f"""
                {_VIDEO_CONTEXT_SELECT}
                LEFT JOIN video_picks p ON p.video_id = v.video_id
                WHERE {where_sql}
                ORDER BY
                    COALESCE(p.picked_at, '') ASC,
                    COALESCE(v.craft_score, -1.0) DESC,
                    COALESCE(v.breakout_ratio, 0.0) DESC
                LIMIT ?
                """,
                [*params, pool_limit],
            ).fetchall()

        return [_row_to_video_with_context(row) for row in rows]

    def record_pick(self, video_id: str, *, picked_at: datetime) -> None:
        picked_iso = _to_utc_iso(picked_at)
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO video_picks (video_id, picked_at, pick_count)
                VALUES (?, ?, 1)
                ON CONFLICT(video_id) DO UPDATE SET
                    picked_at = excluded.picked_at,
                    pick_count = video_picks.pick_count + 1
                """,
                (video_id, picked_iso),
            )

    def list_unscored_candidates(
        self,
        *,
        limit: int = 25,
        exclude_video_ids: Sequence[str] = (),
        breakout_threshold: float = 3.0,
    ) -> list[VideoWithContext]:
        if limit <= 0:
            return []

        excluded = [vid.strip() for vid in exclude_video_ids if vid.strip()]
        base_where = [
            "v.status = 'candidate'",
            "v.craft_score IS NULL",
            "c.trust_state != 'blocked'",
        ]
        base_params: list[object] = []
        if excluded:
            placeholders = ", ".join("?" for _ in excluded)
            base_where.append(f"v.video_id NOT IN ({placeholders})")
            base_params.extend(excluded)
        where_sql = " AND ".join(base_where)

        breakout_quota = max(1, int(round(limit * 0.4))) if limit > 1 else 0

        with sqlite_connection(self._db_path) as conn:
            chosen: list[VideoWithContext] = []
            chosen_ids: set[str] = set()

            if breakout_quota > 0:
                breakout_rows = conn.execute(
                    f"""
                    {_VIDEO_CONTEXT_SELECT}
                    WHERE {where_sql}
                      AND c.trust_state = 'discovered'
                      AND v.breakout_ratio >= ?
                    ORDER BY
                        v.breakout_ratio DESC,
                        v.pre_score DESC,
                        v.discovered_at DESC
                    LIMIT ?
                    """,
                    [*base_params, breakout_threshold, breakout_quota],
                ).fetchall()
                for row in breakout_rows:
                    item = _row_to_video_with_context(row)
                    chosen.append(item)
                    chosen_ids.add(item.video.video_id)

            remaining = limit - len(chosen)
            if remaining > 0:
                top_rows = conn.execute(
                    f"""
                    {_VIDEO_CONTEXT_SELECT}
                    WHERE {where_sql}
                    ORDER BY
                        v.pre_score DESC,
                        COALESCE(v.like_ratio, 0.0) DESC,
                        COALESCE(v.breakout_ratio, 0.0) DESC,
                        v.discovered_at DESC
                    LIMIT ?
                    """,
                    [*base_params, limit],
                ).fetchall()
                for row in top_rows:
                    if len(chosen) >= limit:
                        break
                    item = _row_to_video_with_context(row)
                    if item.video.video_id not in chosen_ids:
                        chosen.append(item)
                        chosen_ids.add(item.video.video_id)

        chosen.sort(
            key=lambda item: (item.video.pre_score, item.video.breakout_ratio or 0.0),
            reverse=True,
        )
        return chosen

    def update_video_status(self, video_id: str, status: str) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                "UPDATE videos SET status = ? WHERE video_id = ?",
                (status, video_id),
            )

    def set_feedback(
        self,
        *,
        video_id: str,
        state: str,
        note: str | None = None,
        updated_at: datetime | None = None,
    ) -> VideoFeedbackRecord:
        ts = updated_at or datetime.now(UTC)
        ts_iso = _to_utc_iso(ts)
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO video_feedback (video_id, state, note, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    state = excluded.state,
                    note = excluded.note,
                    updated_at = excluded.updated_at
                """,
                (video_id, state, note, ts_iso),
            )
            row = conn.execute(
                """
                SELECT video_id, state, note, updated_at
                FROM video_feedback
                WHERE video_id = ?
                """,
                (video_id,),
            ).fetchone()

        return VideoFeedbackRecord(
            video_id=str(row["video_id"]),
            state=str(row["state"]),
            note=str(row["note"]) if row["note"] is not None else None,
            updated_at=_parse_utc_iso(str(row["updated_at"])) or ts,
        )

    def count_channel_feedback(self, channel_id: str, state: str) -> int:
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM video_feedback f
                JOIN videos v ON v.video_id = f.video_id
                WHERE v.channel_id = ? AND f.state = ?
                """,
                (channel_id, state),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def seed_default_sources(
        self, sources: Sequence[tuple[str, str]] = DEFAULT_DISCOVERY_SOURCES
    ) -> int:
        inserted = 0
        with sqlite_connection(self._db_path) as conn:
            for kind, value in sources:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO discovery_sources (kind, value, enabled)
                    VALUES (?, ?, 1)
                    """,
                    (kind, value),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def list_sources(self, *, enabled_only: bool = False) -> list[DiscoverySourceRecord]:
        sql = "SELECT id, kind, value, enabled, last_polled_at FROM discovery_sources"
        if enabled_only:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY kind ASC, value COLLATE NOCASE ASC"
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(sql).fetchall()
        return [_row_to_source(row) for row in rows]

    def get_existing_video_ids(self, video_ids: Sequence[str]) -> set[str]:
        unique_ids = list({vid.strip() for vid in video_ids if vid.strip()})
        if not unique_ids:
            return set()
        found: set[str] = set()
        with sqlite_connection(self._db_path) as conn:
            for idx in range(0, len(unique_ids), 500):
                batch = unique_ids[idx : idx + 500]
                placeholders = ", ".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT video_id FROM videos WHERE video_id IN ({placeholders})",
                    batch,
                ).fetchall()
                found.update(str(row["video_id"]) for row in rows)
        return found

    def add_source(
        self, *, kind: str, value: str, enabled: bool = True
    ) -> tuple[DiscoverySourceRecord, bool]:
        enabled_int = 1 if enabled else 0
        with sqlite_connection(self._db_path) as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO discovery_sources (kind, value, enabled)
                VALUES (?, ?, ?)
                """,
                (kind, value, enabled_int),
            )
            created = cur.rowcount > 0
            row = conn.execute(
                """
                SELECT id, kind, value, enabled, last_polled_at
                FROM discovery_sources
                WHERE kind = ? AND value = ? COLLATE NOCASE
                """,
                (kind, value),
            ).fetchone()
        return _row_to_source(row), created

    def delete_source(self, source_id: int) -> bool:
        with sqlite_connection(self._db_path) as conn:
            cur = conn.execute("DELETE FROM discovery_sources WHERE id = ?", (source_id,))
        return cur.rowcount > 0

    def mark_source_polled(self, source_id: int, polled_at: datetime) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                "UPDATE discovery_sources SET last_polled_at = ? WHERE id = ?",
                (_to_utc_iso(polled_at), source_id),
            )

    def start_discovery_run(self, started_at: datetime) -> int:
        with sqlite_connection(self._db_path) as conn:
            cur = conn.execute(
                "INSERT INTO discovery_runs (started_at) VALUES (?)",
                (_to_utc_iso(started_at),),
            )
            return int(cur.lastrowid or 0)

    def finish_discovery_run(
        self,
        run_id: int,
        *,
        finished_at: datetime,
        candidates_found: int,
        videos_scored: int,
        youtube_quota_used: int,
        error: str | None = None,
    ) -> DiscoveryRunRecord:
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                UPDATE discovery_runs
                SET finished_at = ?,
                    candidates_found = ?,
                    videos_scored = ?,
                    youtube_quota_used = ?,
                    error = ?
                WHERE id = ?
                """,
                (
                    _to_utc_iso(finished_at),
                    candidates_found,
                    videos_scored,
                    youtube_quota_used,
                    error,
                    run_id,
                ),
            )
            row = conn.execute(
                """
                SELECT id, started_at, finished_at, candidates_found,
                       videos_scored, youtube_quota_used, error
                FROM discovery_runs
                WHERE id = ?
                """,
                (run_id,),
            ).fetchone()
        return _row_to_run(row)

    def get_quota_used_since(self, since: datetime) -> int:
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(youtube_quota_used), 0) AS total
                FROM discovery_runs
                WHERE started_at >= ?
                """,
                (_to_utc_iso(since),),
            ).fetchone()
        return int(row["total"]) if row is not None else 0

    def get_videos_scored_since(self, since: datetime) -> int:
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(videos_scored), 0) AS total
                FROM discovery_runs
                WHERE started_at >= ?
                """,
                (_to_utc_iso(since),),
            ).fetchone()
        return int(row["total"]) if row is not None else 0

    def get_stats(self, *, today_start: datetime) -> VideoStatsSnapshot:
        since_iso = _to_utc_iso(today_start)
        with sqlite_connection(self._db_path) as conn:
            today_row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(youtube_quota_used), 0) AS quota_used,
                    COALESCE(SUM(videos_scored), 0) AS scored_today
                FROM discovery_runs
                WHERE started_at >= ?
                """,
                (since_iso,),
            ).fetchone()

            video_counts = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status = 'scored' THEN 1 ELSE 0 END) AS scored,
                    SUM(CASE WHEN status = 'rejected' THEN 1 ELSE 0 END) AS rejected
                FROM videos
                """
            ).fetchone()

            channel_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN trust_state = 'blocked' THEN 1 ELSE 0 END) AS blocked
                FROM video_channels
                """
            ).fetchone()

            topic_rows = conn.execute(
                """
                SELECT lower(je.value) AS topic, COUNT(*) AS cnt
                FROM videos v, json_each(COALESCE(v.topics_json, '[]')) je
                WHERE v.status = 'scored'
                GROUP BY lower(je.value)
                ORDER BY cnt DESC, topic ASC
                LIMIT 15
                """
            ).fetchall()

            last_run_row = conn.execute(
                """
                SELECT id, started_at, finished_at, candidates_found,
                       videos_scored, youtube_quota_used, error
                FROM discovery_runs
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()

        return VideoStatsSnapshot(
            quota_used_today=int(today_row["quota_used"]) if today_row is not None else 0,
            videos_scored_today=int(today_row["scored_today"]) if today_row is not None else 0,
            total_scored_videos=int(video_counts["scored"] or 0) if video_counts else 0,
            total_rejected_videos=int(video_counts["rejected"] or 0) if video_counts else 0,
            total_channels=int(channel_counts["total"] or 0) if channel_counts else 0,
            blocked_channels=int(channel_counts["blocked"] or 0) if channel_counts else 0,
            top_topics=tuple((str(r["topic"]), int(r["cnt"])) for r in topic_rows),
            last_run=_row_to_run(last_run_row) if last_run_row is not None else None,
        )

    def list_sources_for_rotation(
        self, *, kind: str, limit: int
    ) -> list[DiscoverySourceRecord]:
        if limit <= 0:
            return []
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, kind, value, enabled, last_polled_at
                FROM discovery_sources
                WHERE kind = ? AND enabled = 1
                ORDER BY
                    CASE WHEN last_polled_at IS NULL THEN 0 ELSE 1 END ASC,
                    last_polled_at ASC,
                    id ASC
                LIMIT ?
                """,
                (kind, limit),
            ).fetchall()
        return [_row_to_source(row) for row in rows]

    def enqueue_hop(
        self,
        *,
        kind: str,
        value: str,
        discovered_via: str,
        source_video_id: str | None = None,
        created_at: datetime | None = None,
    ) -> bool:
        clean_val = value.strip()
        if not clean_val:
            return False
        created_iso = _to_utc_iso(created_at or datetime.now(UTC))
        with sqlite_connection(self._db_path) as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO discovery_hops (
                    kind, value, source_video_id, discovered_via, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (kind, clean_val, source_video_id, discovered_via, created_iso),
            )
        return cur.rowcount > 0

    def list_pending_hops(self, *, limit: int = 25) -> list[DiscoveryHopRecord]:
        if limit <= 0:
            return []
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, kind, value, source_video_id, discovered_via, processed_at, created_at
                FROM discovery_hops
                WHERE processed_at IS NULL
                ORDER BY id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_row_to_hop(row) for row in rows]

    def mark_hop_processed(self, hop_id: int, *, processed_at: datetime) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                "UPDATE discovery_hops SET processed_at = ? WHERE id = ?",
                (_to_utc_iso(processed_at), hop_id),
            )


def _row_to_source(row: sqlite3.Row) -> DiscoverySourceRecord:
    return DiscoverySourceRecord(
        id=int(row["id"]),
        kind=str(row["kind"]),
        value=str(row["value"]),
        enabled=bool(row["enabled"]),
        last_polled_at=_parse_utc_iso(row["last_polled_at"]),
    )


def _row_to_run(row: sqlite3.Row) -> DiscoveryRunRecord:
    return DiscoveryRunRecord(
        id=int(row["id"]),
        started_at=_parse_utc_iso(str(row["started_at"])) or datetime.now(UTC),
        finished_at=_parse_utc_iso(row["finished_at"]),
        candidates_found=int(row["candidates_found"] or 0),
        videos_scored=int(row["videos_scored"] or 0),
        youtube_quota_used=int(row["youtube_quota_used"] or 0),
        error=str(row["error"]) if row["error"] is not None else None,
    )


def _row_to_hop(row: sqlite3.Row) -> DiscoveryHopRecord:
    return DiscoveryHopRecord(
        id=int(row["id"]),
        kind=str(row["kind"]),
        value=str(row["value"]),
        source_video_id=(
            str(row["source_video_id"]) if row["source_video_id"] is not None else None
        ),
        discovered_via=str(row["discovered_via"]),
        processed_at=_parse_utc_iso(row["processed_at"]),
        created_at=_parse_utc_iso(str(row["created_at"])) or datetime.now(UTC),
    )
