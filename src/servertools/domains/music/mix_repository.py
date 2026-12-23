import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

from servertools.core.db import sqlite_connection

VerdictValue = Literal["human", "suspect", "ai_slop"]
VerdictSource = Literal["provenance_rules", "llm", "manual", "blocklist"]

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
"""


def normalize_artist_key(name: str) -> str:
    return " ".join(name.strip().split()).casefold()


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


class SqliteMusicMixRepository:
    """SQLite-backed persistence for music entity caches and Anti-AI-Slop artist verdicts."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.executescript(_SCHEMA_SQL)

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
