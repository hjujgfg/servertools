import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

from servertools.core.db import sqlite_connection

VerdictValue = Literal["human", "suspect", "ai_slop"]
VerdictSource = Literal["provenance_rules", "llm", "manual", "blocklist"]
BucketName = Literal["anchor", "close_orbit", "outer_orbit", "bridge_wildcard"]

DEFAULT_BUCKET_WEIGHTS: dict[str, float] = {
    "anchor": 0.20,
    "close_orbit": 0.35,
    "outer_orbit": 0.25,
    "bridge_wildcard": 0.20,
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS music_entity_cache (
    namespace TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    PRIMARY KEY (namespace, cache_key)
);
CREATE INDEX IF NOT EXISTS idx_music_entity_cache_expires_at
    ON music_entity_cache(expires_at);

CREATE TABLE IF NOT EXISTS artist_verdicts (
    artist_key TEXT PRIMARY KEY,
    artist_name TEXT NOT NULL,
    mbid TEXT,
    verdict TEXT NOT NULL,
    confidence REAL NOT NULL,
    source TEXT NOT NULL,
    signals_json TEXT NOT NULL,
    reason TEXT,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_artist_verdicts_mbid
    ON artist_verdicts(mbid);
CREATE INDEX IF NOT EXISTS idx_artist_verdicts_verdict
    ON artist_verdicts(verdict);

CREATE TABLE IF NOT EXISTS music_mix_profiles (
    slug TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    config_json TEXT NOT NULL,
    youtube_playlist_id TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS music_mixes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_slug TEXT NOT NULL,
    mix_date TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    seed_json TEXT NOT NULL,
    adventurousness REAL NOT NULL,
    youtube_playlist_id TEXT,
    synced_at TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_music_mixes_profile_created
    ON music_mixes(profile_slug, created_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS music_mix_items (
    mix_id INTEGER NOT NULL REFERENCES music_mixes(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    artist TEXT NOT NULL,
    track TEXT NOT NULL,
    artist_mbid TEXT,
    recording_mbid TEXT,
    youtube_video_id TEXT,
    bucket TEXT NOT NULL,
    bridge_strategy TEXT,
    bridge_genre TEXT,
    reason TEXT,
    trace_json TEXT,
    outcome TEXT,
    PRIMARY KEY (mix_id, position)
);
CREATE INDEX IF NOT EXISTS idx_music_mix_items_artist
    ON music_mix_items(artist COLLATE NOCASE);

CREATE TABLE IF NOT EXISTS music_bridge_stats (
    bridge_strategy TEXT NOT NULL,
    bridge_genre TEXT NOT NULL,
    shown_count INTEGER NOT NULL DEFAULT 0,
    played_count INTEGER NOT NULL DEFAULT 0,
    loved_count INTEGER NOT NULL DEFAULT 0,
    skipped_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (bridge_strategy, bridge_genre)
);

CREATE TABLE IF NOT EXISTS music_yt_tracks (
    artist TEXT NOT NULL,
    track TEXT NOT NULL,
    video_id TEXT,
    title TEXT,
    channel TEXT,
    is_art_track INTEGER NOT NULL DEFAULT 0,
    distributor TEXT,
    released_on TEXT,
    resolved_via TEXT,
    resolved_at TEXT NOT NULL,
    PRIMARY KEY (artist COLLATE NOCASE, track COLLATE NOCASE)
);
"""


def normalize_artist_key(name: str) -> str:
    return " ".join(name.strip().split()).casefold()


def normalize_track_key(artist: str, track: str) -> tuple[str, str]:
    return (normalize_artist_key(artist), " ".join(track.strip().split()).casefold())


def _to_utc_iso(dt: datetime) -> str:
    utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return utc_dt.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


@dataclass(frozen=True)
class CachedEntity:
    namespace: str
    cache_key: str
    payload: Any
    fetched_at: datetime
    expires_at: datetime


@dataclass(frozen=True)
class ArtistVerdictRecord:
    artist_key: str
    artist_name: str
    mbid: str | None
    verdict: VerdictValue
    confidence: float
    source: VerdictSource
    signals: dict[str, Any]
    reason: str | None
    updated_at: datetime


@dataclass(frozen=True)
class MixProfile:
    slug: str
    name: str
    target_size: int = 16
    adventurousness: float = 0.5
    bucket_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_BUCKET_WEIGHTS))
    seed_source: str = "recent_scrobbles"
    seed_lookback_days: int = 30
    cooldown_days: int = 45
    context_prompt: str | None = None
    include_tags: tuple[str, ...] = ()
    exclude_tags: tuple[str, ...] = ()
    youtube_playlist_id: str | None = None
    updated_at: datetime | None = None


def default_daily_profile(*, default_size: int = 16) -> MixProfile:
    return MixProfile(
        slug="daily",
        name="Daily Mix (servertools)",
        target_size=default_size,
        adventurousness=0.5,
        bucket_weights=dict(DEFAULT_BUCKET_WEIGHTS),
        seed_source="recent_scrobbles",
        seed_lookback_days=30,
        cooldown_days=45,
    )


@dataclass(frozen=True)
class MixItemInput:
    artist: str
    track: str
    bucket: BucketName
    artist_mbid: str | None = None
    recording_mbid: str | None = None
    youtube_video_id: str | None = None
    bridge_strategy: str | None = None
    bridge_genre: str | None = None
    reason: str | None = None
    trace: tuple[str, ...] = ()
    outcome: str | None = None


@dataclass(frozen=True)
class MixItemRecord:
    mix_id: int
    position: int
    artist: str
    track: str
    bucket: BucketName
    artist_mbid: str | None = None
    recording_mbid: str | None = None
    youtube_video_id: str | None = None
    bridge_strategy: str | None = None
    bridge_genre: str | None = None
    reason: str | None = None
    trace: tuple[str, ...] = ()
    outcome: str | None = None


@dataclass(frozen=True)
class MixRecord:
    id: int
    profile_slug: str
    mix_date: str
    title: str
    description: str
    seed: dict[str, Any]
    adventurousness: float
    youtube_playlist_id: str | None
    synced_at: datetime | None
    created_at: datetime
    items: tuple[MixItemRecord, ...]


@dataclass(frozen=True)
class BridgeStatRecord:
    bridge_strategy: str
    bridge_genre: str
    shown_count: int
    played_count: int
    loved_count: int
    skipped_count: int
    updated_at: datetime


class MusicEntityCacheRepository(Protocol):
    def get_cached(
        self,
        namespace: str,
        cache_key: str,
        *,
        now: datetime | None = None,
    ) -> CachedEntity | None: ...

    def set_cached(
        self,
        namespace: str,
        cache_key: str,
        payload: Any,
        *,
        ttl_seconds: int,
        now: datetime | None = None,
    ) -> None: ...

    def delete_cached(self, namespace: str, cache_key: str) -> bool: ...


class ArtistVerdictRepository(Protocol):
    def get_verdict(self, artist_key: str) -> ArtistVerdictRecord | None: ...

    def get_verdict_by_mbid(self, mbid: str) -> ArtistVerdictRecord | None: ...

    def upsert_verdict(
        self,
        *,
        artist_name: str,
        verdict: VerdictValue,
        confidence: float,
        source: VerdictSource,
        signals: dict[str, Any],
        reason: str | None = None,
        mbid: str | None = None,
        artist_key: str | None = None,
        updated_at: datetime | None = None,
    ) -> ArtistVerdictRecord: ...

    def list_verdicts(
        self, *, verdict: VerdictValue | None = None, limit: int = 100
    ) -> list[ArtistVerdictRecord]: ...


@dataclass(frozen=True)
class YouTubeTrackRecord:
    artist: str
    track: str
    video_id: str | None
    title: str | None = None
    channel: str | None = None
    is_art_track: bool = False
    distributor: str | None = None
    released_on: str | None = None
    resolved_via: str | None = None
    resolved_at: datetime | None = None


class YouTubeTrackCacheRepository(Protocol):
    def get_yt_track(self, *, artist: str, track: str) -> YouTubeTrackRecord | None: ...

    def upsert_yt_track(
        self, record: YouTubeTrackRecord, *, now: datetime | None = None
    ) -> YouTubeTrackRecord: ...


class MixStorageRepository(Protocol):
    def get_profile(self, slug: str) -> MixProfile | None: ...

    def upsert_profile(
        self, profile: MixProfile, *, now: datetime | None = None
    ) -> MixProfile: ...

    def list_profiles(self) -> list[MixProfile]: ...

    def update_profile_playlist_id(
        self, slug: str, youtube_playlist_id: str, *, now: datetime | None = None
    ) -> None: ...

    def save_mix(
        self,
        *,
        profile_slug: str,
        mix_date: str,
        title: str,
        description: str,
        seed: dict[str, Any],
        adventurousness: float,
        items: list[MixItemInput],
        youtube_playlist_id: str | None = None,
        created_at: datetime | None = None,
    ) -> MixRecord: ...

    def get_mix(self, mix_id: int) -> MixRecord | None: ...

    def get_latest_mix(self, profile_slug: str) -> MixRecord | None: ...

    def update_mix_item_video_id(
        self, *, mix_id: int, position: int, video_id: str
    ) -> None: ...

    def mark_mix_synced(
        self,
        *,
        mix_id: int,
        youtube_playlist_id: str,
        synced_at: datetime | None = None,
    ) -> MixRecord | None: ...

    def list_mixes_since(
        self,
        *,
        since: datetime,
        profile_slug: str | None = None,
        limit: int = 100,
    ) -> list[MixRecord]: ...

    def update_mix_item_outcome(
        self, *, mix_id: int, position: int, outcome: str
    ) -> None: ...

    def list_recent_mix_artists_and_tracks(
        self, *, since: datetime
    ) -> tuple[set[str], set[tuple[str, str]]]: ...

    def list_recent_primary_seed_artists(self, *, since: datetime) -> set[str]: ...

    def list_bridge_stats(self) -> list[BridgeStatRecord]: ...

    def rebuild_bridge_stats(
        self, *, now: datetime | None = None
    ) -> list[BridgeStatRecord]: ...


def _row_to_verdict(row: sqlite3.Row) -> ArtistVerdictRecord:
    raw_signals = str(row["signals_json"])
    try:
        parsed_signals = json.loads(raw_signals)
        signals = parsed_signals if isinstance(parsed_signals, dict) else {}
    except ValueError:
        signals = {}

    return ArtistVerdictRecord(
        artist_key=str(row["artist_key"]),
        artist_name=str(row["artist_name"]),
        mbid=str(row["mbid"]) if row["mbid"] is not None else None,
        verdict=row["verdict"],
        confidence=float(row["confidence"]),
        source=row["source"],
        signals=signals,
        reason=str(row["reason"]) if row["reason"] is not None else None,
        updated_at=_parse_utc_iso(str(row["updated_at"])),
    )


def _row_to_profile(row: sqlite3.Row) -> MixProfile:
    try:
        cfg = json.loads(str(row["config_json"]))
        if not isinstance(cfg, dict):
            cfg = {}
    except ValueError:
        cfg = {}

    raw_weights = cfg.get("bucket_weights")
    if isinstance(raw_weights, dict):
        bucket_weights = {
            k: float(raw_weights.get(k, DEFAULT_BUCKET_WEIGHTS[k]))
            for k in DEFAULT_BUCKET_WEIGHTS
        }
    else:
        bucket_weights = dict(DEFAULT_BUCKET_WEIGHTS)

    return MixProfile(
        slug=str(row["slug"]),
        name=str(row["name"]),
        target_size=int(cfg.get("target_size", 16)),
        adventurousness=float(cfg.get("adventurousness", 0.5)),
        bucket_weights=bucket_weights,
        seed_source=str(cfg.get("seed_source", "recent_scrobbles")),
        seed_lookback_days=int(cfg.get("seed_lookback_days", 30)),
        cooldown_days=int(cfg.get("cooldown_days", 45)),
        context_prompt=(
            str(cfg["context_prompt"]) if cfg.get("context_prompt") is not None else None
        ),
        include_tags=tuple(str(t) for t in (cfg.get("include_tags") or []) if str(t).strip()),
        exclude_tags=tuple(str(t) for t in (cfg.get("exclude_tags") or []) if str(t).strip()),
        youtube_playlist_id=(
            str(row["youtube_playlist_id"]) if row["youtube_playlist_id"] is not None else None
        ),
        updated_at=_parse_utc_iso(str(row["updated_at"])),
    )


def _row_to_mix_item(row: sqlite3.Row) -> MixItemRecord:
    raw_trace = row["trace_json"]
    trace: tuple[str, ...] = ()
    if raw_trace:
        try:
            parsed = json.loads(str(raw_trace))
            if isinstance(parsed, list):
                trace = tuple(str(x) for x in parsed)
        except ValueError:
            trace = ()
    return MixItemRecord(
        mix_id=int(row["mix_id"]),
        position=int(row["position"]),
        artist=str(row["artist"]),
        track=str(row["track"]),
        bucket=row["bucket"],
        artist_mbid=str(row["artist_mbid"]) if row["artist_mbid"] is not None else None,
        recording_mbid=str(row["recording_mbid"]) if row["recording_mbid"] is not None else None,
        youtube_video_id=(
            str(row["youtube_video_id"]) if row["youtube_video_id"] is not None else None
        ),
        bridge_strategy=str(row["bridge_strategy"]) if row["bridge_strategy"] is not None else None,
        bridge_genre=str(row["bridge_genre"]) if row["bridge_genre"] is not None else None,
        reason=str(row["reason"]) if row["reason"] is not None else None,
        trace=trace,
        outcome=str(row["outcome"]) if row["outcome"] is not None else None,
    )


def _row_to_mix(row: sqlite3.Row, item_rows: list[sqlite3.Row]) -> MixRecord:
    try:
        seed = json.loads(str(row["seed_json"]))
        if not isinstance(seed, dict):
            seed = {}
    except ValueError:
        seed = {}
    return MixRecord(
        id=int(row["id"]),
        profile_slug=str(row["profile_slug"]),
        mix_date=str(row["mix_date"]),
        title=str(row["title"]),
        description=str(row["description"]),
        seed=seed,
        adventurousness=float(row["adventurousness"]),
        youtube_playlist_id=(
            str(row["youtube_playlist_id"]) if row["youtube_playlist_id"] is not None else None
        ),
        synced_at=_parse_utc_iso(str(row["synced_at"])) if row["synced_at"] else None,
        created_at=_parse_utc_iso(str(row["created_at"])),
        items=tuple(_row_to_mix_item(r) for r in item_rows),
    )


class SqliteMusicMixRepository:
    """SQLite-backed persistence for music caches, verdicts, mix profiles, and generated mixes."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.executescript(_SCHEMA_SQL)

    # --- Entity cache ---

    def get_cached(
        self,
        namespace: str,
        cache_key: str,
        *,
        now: datetime | None = None,
    ) -> CachedEntity | None:
        current = now or datetime.now(UTC)
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT namespace, cache_key, payload_json, fetched_at, expires_at
                FROM music_entity_cache
                WHERE namespace = ? AND cache_key = ?
                """,
                (namespace, cache_key),
            ).fetchone()
        if row is None:
            return None

        expires_at = _parse_utc_iso(str(row["expires_at"]))
        if expires_at <= current:
            return None

        try:
            payload = json.loads(str(row["payload_json"]))
        except ValueError:
            return None

        return CachedEntity(
            namespace=str(row["namespace"]),
            cache_key=str(row["cache_key"]),
            payload=payload,
            fetched_at=_parse_utc_iso(str(row["fetched_at"])),
            expires_at=expires_at,
        )

    def set_cached(
        self,
        namespace: str,
        cache_key: str,
        payload: Any,
        *,
        ttl_seconds: int,
        now: datetime | None = None,
    ) -> None:
        current = now or datetime.now(UTC)
        fetched_iso = _to_utc_iso(current)
        expires_iso = _to_utc_iso(current + timedelta(seconds=max(ttl_seconds, 1)))
        payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO music_entity_cache (
                    namespace, cache_key, payload_json, fetched_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(namespace, cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    fetched_at = excluded.fetched_at,
                    expires_at = excluded.expires_at
                """,
                (namespace, cache_key, payload_json, fetched_iso, expires_iso),
            )

    def delete_cached(self, namespace: str, cache_key: str) -> bool:
        with sqlite_connection(self._db_path) as conn:
            cur = conn.execute(
                "DELETE FROM music_entity_cache WHERE namespace = ? AND cache_key = ?",
                (namespace, cache_key),
            )
        return cur.rowcount > 0

    # --- Artist verdicts ---

    def get_verdict(self, artist_key: str) -> ArtistVerdictRecord | None:
        key = normalize_artist_key(artist_key)
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT artist_key, artist_name, mbid, verdict, confidence, source,
                       signals_json, reason, updated_at
                FROM artist_verdicts
                WHERE artist_key = ?
                """,
                (key,),
            ).fetchone()
        return _row_to_verdict(row) if row is not None else None

    def get_verdict_by_mbid(self, mbid: str) -> ArtistVerdictRecord | None:
        clean_mbid = mbid.strip()
        if not clean_mbid:
            return None
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT artist_key, artist_name, mbid, verdict, confidence, source,
                       signals_json, reason, updated_at
                FROM artist_verdicts
                WHERE mbid = ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (clean_mbid,),
            ).fetchone()
        return _row_to_verdict(row) if row is not None else None

    def upsert_verdict(
        self,
        *,
        artist_name: str,
        verdict: VerdictValue,
        confidence: float,
        source: VerdictSource,
        signals: dict[str, Any],
        reason: str | None = None,
        mbid: str | None = None,
        artist_key: str | None = None,
        updated_at: datetime | None = None,
    ) -> ArtistVerdictRecord:
        key = normalize_artist_key(artist_key or artist_name)
        ts = updated_at or datetime.now(UTC)
        updated_iso = _to_utc_iso(ts)
        signals_json = json.dumps(signals, ensure_ascii=False, separators=(",", ":"))
        clean_mbid = mbid.strip() if mbid and mbid.strip() else None

        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO artist_verdicts (
                    artist_key, artist_name, mbid, verdict, confidence, source,
                    signals_json, reason, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artist_key) DO UPDATE SET
                    artist_name = excluded.artist_name,
                    mbid = COALESCE(excluded.mbid, artist_verdicts.mbid),
                    verdict = excluded.verdict,
                    confidence = excluded.confidence,
                    source = excluded.source,
                    signals_json = excluded.signals_json,
                    reason = excluded.reason,
                    updated_at = excluded.updated_at
                """,
                (
                    key,
                    artist_name.strip(),
                    clean_mbid,
                    verdict,
                    float(confidence),
                    source,
                    signals_json,
                    reason,
                    updated_iso,
                ),
            )
            row = conn.execute(
                """
                SELECT artist_key, artist_name, mbid, verdict, confidence, source,
                       signals_json, reason, updated_at
                FROM artist_verdicts
                WHERE artist_key = ?
                """,
                (key,),
            ).fetchone()
        return _row_to_verdict(row)

    def list_verdicts(
        self, *, verdict: VerdictValue | None = None, limit: int = 100
    ) -> list[ArtistVerdictRecord]:
        with sqlite_connection(self._db_path) as conn:
            if verdict is not None:
                rows = conn.execute(
                    """
                    SELECT artist_key, artist_name, mbid, verdict, confidence, source,
                           signals_json, reason, updated_at
                    FROM artist_verdicts
                    WHERE verdict = ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (verdict, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT artist_key, artist_name, mbid, verdict, confidence, source,
                           signals_json, reason, updated_at
                    FROM artist_verdicts
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [_row_to_verdict(row) for row in rows]

    # --- Mix profiles ---

    def get_profile(self, slug: str) -> MixProfile | None:
        clean_slug = slug.strip().lower()
        if not clean_slug:
            return None
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT slug, name, config_json, youtube_playlist_id, updated_at
                FROM music_mix_profiles
                WHERE slug = ?
                """,
                (clean_slug,),
            ).fetchone()
        return _row_to_profile(row) if row is not None else None

    def upsert_profile(
        self, profile: MixProfile, *, now: datetime | None = None
    ) -> MixProfile:
        clean_slug = profile.slug.strip().lower()
        ts = now or datetime.now(UTC)
        updated_iso = _to_utc_iso(ts)
        config = {
            "target_size": int(profile.target_size),
            "adventurousness": float(profile.adventurousness),
            "bucket_weights": {
                k: float(profile.bucket_weights.get(k, DEFAULT_BUCKET_WEIGHTS[k]))
                for k in DEFAULT_BUCKET_WEIGHTS
            },
            "seed_source": profile.seed_source.strip() or "recent_scrobbles",
            "seed_lookback_days": int(profile.seed_lookback_days),
            "cooldown_days": int(profile.cooldown_days),
            "context_prompt": profile.context_prompt,
            "include_tags": list(profile.include_tags),
            "exclude_tags": list(profile.exclude_tags),
        }
        config_json = json.dumps(config, ensure_ascii=False, separators=(",", ":"))
        playlist_id = (
            profile.youtube_playlist_id.strip()
            if profile.youtube_playlist_id and profile.youtube_playlist_id.strip()
            else None
        )
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO music_mix_profiles (
                    slug, name, config_json, youtube_playlist_id, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    name = excluded.name,
                    config_json = excluded.config_json,
                    youtube_playlist_id = excluded.youtube_playlist_id,
                    updated_at = excluded.updated_at
                """,
                (clean_slug, profile.name.strip(), config_json, playlist_id, updated_iso),
            )
            row = conn.execute(
                """
                SELECT slug, name, config_json, youtube_playlist_id, updated_at
                FROM music_mix_profiles
                WHERE slug = ?
                """,
                (clean_slug,),
            ).fetchone()
        return _row_to_profile(row)

    def list_profiles(self) -> list[MixProfile]:
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT slug, name, config_json, youtube_playlist_id, updated_at
                FROM music_mix_profiles
                ORDER BY slug ASC
                """
            ).fetchall()
        return [_row_to_profile(row) for row in rows]

    # --- Mixes & items ---

    def save_mix(
        self,
        *,
        profile_slug: str,
        mix_date: str,
        title: str,
        description: str,
        seed: dict[str, Any],
        adventurousness: float,
        items: list[MixItemInput],
        youtube_playlist_id: str | None = None,
        created_at: datetime | None = None,
    ) -> MixRecord:
        ts = created_at or datetime.now(UTC)
        created_iso = _to_utc_iso(ts)
        seed_json = json.dumps(seed, ensure_ascii=False, separators=(",", ":"))

        with sqlite_connection(self._db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO music_mixes (
                    profile_slug, mix_date, title, description, seed_json,
                    adventurousness, youtube_playlist_id, synced_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    profile_slug.strip().lower(),
                    mix_date,
                    title.strip(),
                    description.strip(),
                    seed_json,
                    float(adventurousness),
                    youtube_playlist_id,
                    created_iso,
                ),
            )
            mix_id = int(cur.lastrowid)
            for position, item in enumerate(items, start=1):
                trace_json = (
                    json.dumps(list(item.trace), ensure_ascii=False, separators=(",", ":"))
                    if item.trace
                    else None
                )
                conn.execute(
                    """
                    INSERT INTO music_mix_items (
                        mix_id, position, artist, track, artist_mbid, recording_mbid,
                        youtube_video_id, bucket, bridge_strategy, bridge_genre,
                        reason, trace_json, outcome
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mix_id,
                        position,
                        item.artist,
                        item.track,
                        item.artist_mbid,
                        item.recording_mbid,
                        item.youtube_video_id,
                        item.bucket,
                        item.bridge_strategy,
                        item.bridge_genre,
                        item.reason,
                        trace_json,
                        item.outcome,
                    ),
                )
            mix_row = conn.execute(
                """
                SELECT id, profile_slug, mix_date, title, description, seed_json,
                       adventurousness, youtube_playlist_id, synced_at, created_at
                FROM music_mixes
                WHERE id = ?
                """,
                (mix_id,),
            ).fetchone()
            item_rows = conn.execute(
                """
                SELECT mix_id, position, artist, track, artist_mbid, recording_mbid,
                       youtube_video_id, bucket, bridge_strategy, bridge_genre,
                       reason, trace_json, outcome
                FROM music_mix_items
                WHERE mix_id = ?
                ORDER BY position ASC
                """,
                (mix_id,),
            ).fetchall()
        return _row_to_mix(mix_row, item_rows)

    def get_mix(self, mix_id: int) -> MixRecord | None:
        with sqlite_connection(self._db_path) as conn:
            mix_row = conn.execute(
                """
                SELECT id, profile_slug, mix_date, title, description, seed_json,
                       adventurousness, youtube_playlist_id, synced_at, created_at
                FROM music_mixes
                WHERE id = ?
                """,
                (mix_id,),
            ).fetchone()
            if mix_row is None:
                return None
            item_rows = conn.execute(
                """
                SELECT mix_id, position, artist, track, artist_mbid, recording_mbid,
                       youtube_video_id, bucket, bridge_strategy, bridge_genre,
                       reason, trace_json, outcome
                FROM music_mix_items
                WHERE mix_id = ?
                ORDER BY position ASC
                """,
                (mix_id,),
            ).fetchall()
        return _row_to_mix(mix_row, item_rows)

    def get_latest_mix(self, profile_slug: str) -> MixRecord | None:
        clean_slug = profile_slug.strip().lower()
        with sqlite_connection(self._db_path) as conn:
            mix_row = conn.execute(
                """
                SELECT id, profile_slug, mix_date, title, description, seed_json,
                       adventurousness, youtube_playlist_id, synced_at, created_at
                FROM music_mixes
                WHERE profile_slug = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (clean_slug,),
            ).fetchone()
            if mix_row is None:
                return None
            item_rows = conn.execute(
                """
                SELECT mix_id, position, artist, track, artist_mbid, recording_mbid,
                       youtube_video_id, bucket, bridge_strategy, bridge_genre,
                       reason, trace_json, outcome
                FROM music_mix_items
                WHERE mix_id = ?
                ORDER BY position ASC
                """,
                (int(mix_row["id"]),),
            ).fetchall()
        return _row_to_mix(mix_row, item_rows)

    def list_recent_mix_artists_and_tracks(
        self, *, since: datetime
    ) -> tuple[set[str], set[tuple[str, str]]]:
        since_iso = _to_utc_iso(since)
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT i.artist, i.track
                FROM music_mix_items i
                JOIN music_mixes m ON m.id = i.mix_id
                WHERE m.created_at >= ?
                """,
                (since_iso,),
            ).fetchall()
        artists: set[str] = set()
        tracks: set[tuple[str, str]] = set()
        for row in rows:
            a_key, t_key = normalize_track_key(str(row["artist"]), str(row["track"]))
            artists.add(a_key)
            tracks.add((a_key, t_key))
        return artists, tracks

    def list_recent_primary_seed_artists(self, *, since: datetime) -> set[str]:
        since_iso = _to_utc_iso(since)
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT seed_json
                FROM music_mixes
                WHERE created_at >= ?
                """,
                (since_iso,),
            ).fetchall()
        primaries: set[str] = set()
        for row in rows:
            try:
                seed = json.loads(str(row["seed_json"]))
            except ValueError:
                continue
            if isinstance(seed, dict):
                primary = seed.get("primary_artist")
                if isinstance(primary, str) and primary.strip():
                    primaries.add(normalize_artist_key(primary))
        return primaries

    def list_mixes_since(
        self,
        *,
        since: datetime,
        profile_slug: str | None = None,
        limit: int = 100,
    ) -> list[MixRecord]:
        since_iso = _to_utc_iso(since)
        with sqlite_connection(self._db_path) as conn:
            if profile_slug is not None and profile_slug.strip():
                mix_rows = conn.execute(
                    """
                    SELECT id, profile_slug, mix_date, title, description, seed_json,
                           adventurousness, youtube_playlist_id, synced_at, created_at
                    FROM music_mixes
                    WHERE created_at >= ? AND profile_slug = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (since_iso, profile_slug.strip().lower(), limit),
                ).fetchall()
            else:
                mix_rows = conn.execute(
                    """
                    SELECT id, profile_slug, mix_date, title, description, seed_json,
                           adventurousness, youtube_playlist_id, synced_at, created_at
                    FROM music_mixes
                    WHERE created_at >= ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (since_iso, limit),
                ).fetchall()

            mixes: list[MixRecord] = []
            for mix_row in mix_rows:
                item_rows = conn.execute(
                    """
                    SELECT mix_id, position, artist, track, artist_mbid, recording_mbid,
                           youtube_video_id, bucket, bridge_strategy, bridge_genre,
                           reason, trace_json, outcome
                    FROM music_mix_items
                    WHERE mix_id = ?
                    ORDER BY position ASC
                    """,
                    (int(mix_row["id"]),),
                ).fetchall()
                mixes.append(_row_to_mix(mix_row, item_rows))
        return mixes

    def update_mix_item_outcome(
        self, *, mix_id: int, position: int, outcome: str
    ) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                UPDATE music_mix_items
                SET outcome = ?
                WHERE mix_id = ? AND position = ?
                """,
                (outcome.strip(), mix_id, position),
            )

    def list_bridge_stats(self) -> list[BridgeStatRecord]:
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT bridge_strategy, bridge_genre, shown_count, played_count,
                       loved_count, skipped_count, updated_at
                FROM music_bridge_stats
                ORDER BY (loved_count * 2 + played_count - skipped_count) DESC,
                         shown_count DESC,
                         bridge_genre ASC
                """
            ).fetchall()
        return [
            BridgeStatRecord(
                bridge_strategy=str(r["bridge_strategy"]),
                bridge_genre=str(r["bridge_genre"]),
                shown_count=int(r["shown_count"]),
                played_count=int(r["played_count"]),
                loved_count=int(r["loved_count"]),
                skipped_count=int(r["skipped_count"]),
                updated_at=_parse_utc_iso(str(r["updated_at"])),
            )
            for r in rows
        ]

    def rebuild_bridge_stats(
        self, *, now: datetime | None = None
    ) -> list[BridgeStatRecord]:
        updated_iso = _to_utc_iso(now or datetime.now(UTC))
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    bridge_strategy,
                    LOWER(TRIM(bridge_genre)) AS norm_genre,
                    COUNT(*) AS shown_count,
                    SUM(CASE WHEN outcome IN ('played', 'loved') THEN 1 ELSE 0 END) AS played_count,
                    SUM(CASE WHEN outcome = 'loved' THEN 1 ELSE 0 END) AS loved_count,
                    SUM(CASE WHEN outcome IN ('skipped', 'ai_slop') THEN 1 ELSE 0 END)
                        AS skipped_count
                FROM music_mix_items
                WHERE bridge_strategy IS NOT NULL
                  AND TRIM(bridge_strategy) != ''
                  AND bridge_genre IS NOT NULL
                  AND TRIM(bridge_genre) != ''
                GROUP BY bridge_strategy, LOWER(TRIM(bridge_genre))
                """
            ).fetchall()
            conn.execute("DELETE FROM music_bridge_stats")
            for row in rows:
                conn.execute(
                    """
                    INSERT INTO music_bridge_stats (
                        bridge_strategy, bridge_genre, shown_count, played_count,
                        loved_count, skipped_count, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(row["bridge_strategy"]),
                        str(row["norm_genre"]),
                        int(row["shown_count"]),
                        int(row["played_count"] or 0),
                        int(row["loved_count"] or 0),
                        int(row["skipped_count"] or 0),
                        updated_iso,
                    ),
                )
        return self.list_bridge_stats()

    # --- YouTube track resolution cache & sync state ---

    def get_yt_track(self, *, artist: str, track: str) -> YouTubeTrackRecord | None:
        with sqlite_connection(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT artist, track, video_id, title, channel, is_art_track,
                       distributor, released_on, resolved_via, resolved_at
                FROM music_yt_tracks
                WHERE artist = ? COLLATE NOCASE AND track = ? COLLATE NOCASE
                """,
                (artist.strip(), track.strip()),
            ).fetchone()
        if row is None:
            return None
        return YouTubeTrackRecord(
            artist=str(row["artist"]),
            track=str(row["track"]),
            video_id=str(row["video_id"]) if row["video_id"] is not None else None,
            title=str(row["title"]) if row["title"] is not None else None,
            channel=str(row["channel"]) if row["channel"] is not None else None,
            is_art_track=bool(row["is_art_track"]),
            distributor=str(row["distributor"]) if row["distributor"] is not None else None,
            released_on=str(row["released_on"]) if row["released_on"] is not None else None,
            resolved_via=str(row["resolved_via"]) if row["resolved_via"] is not None else None,
            resolved_at=_parse_utc_iso(str(row["resolved_at"])),
        )

    def upsert_yt_track(
        self, record: YouTubeTrackRecord, *, now: datetime | None = None
    ) -> YouTubeTrackRecord:
        ts = record.resolved_at or now or datetime.now(UTC)
        resolved_iso = _to_utc_iso(ts)
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO music_yt_tracks (
                    artist, track, video_id, title, channel, is_art_track,
                    distributor, released_on, resolved_via, resolved_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artist, track) DO UPDATE SET
                    video_id = excluded.video_id,
                    title = excluded.title,
                    channel = excluded.channel,
                    is_art_track = excluded.is_art_track,
                    distributor = excluded.distributor,
                    released_on = excluded.released_on,
                    resolved_via = excluded.resolved_via,
                    resolved_at = excluded.resolved_at
                """,
                (
                    record.artist.strip(),
                    record.track.strip(),
                    record.video_id,
                    record.title,
                    record.channel,
                    1 if record.is_art_track else 0,
                    record.distributor,
                    record.released_on,
                    record.resolved_via,
                    resolved_iso,
                ),
            )
        return YouTubeTrackRecord(
            artist=record.artist.strip(),
            track=record.track.strip(),
            video_id=record.video_id,
            title=record.title,
            channel=record.channel,
            is_art_track=record.is_art_track,
            distributor=record.distributor,
            released_on=record.released_on,
            resolved_via=record.resolved_via,
            resolved_at=ts,
        )

    def update_profile_playlist_id(
        self, slug: str, youtube_playlist_id: str, *, now: datetime | None = None
    ) -> None:
        clean_slug = slug.strip().lower()
        updated_iso = _to_utc_iso(now or datetime.now(UTC))
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                UPDATE music_mix_profiles
                SET youtube_playlist_id = ?, updated_at = ?
                WHERE slug = ?
                """,
                (youtube_playlist_id.strip(), updated_iso, clean_slug),
            )

    def update_mix_item_video_id(
        self, *, mix_id: int, position: int, video_id: str
    ) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                UPDATE music_mix_items
                SET youtube_video_id = ?
                WHERE mix_id = ? AND position = ?
                """,
                (video_id.strip(), mix_id, position),
            )

    def mark_mix_synced(
        self,
        *,
        mix_id: int,
        youtube_playlist_id: str,
        synced_at: datetime | None = None,
    ) -> MixRecord | None:
        synced_iso = _to_utc_iso(synced_at or datetime.now(UTC))
        with sqlite_connection(self._db_path) as conn:
            conn.execute(
                """
                UPDATE music_mixes
                SET youtube_playlist_id = ?, synced_at = ?
                WHERE id = ?
                """,
                (youtube_playlist_id.strip(), synced_iso, mix_id),
            )
        return self.get_mix(mix_id)
