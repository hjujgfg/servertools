import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from servertools.core.db import sqlite_connection

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scrobbles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    artist TEXT NOT NULL,
    track TEXT NOT NULL,
    album TEXT,
    played_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(artist COLLATE NOCASE, track COLLATE NOCASE, played_at)
);
CREATE INDEX IF NOT EXISTS idx_scrobbles_played_at ON scrobbles(played_at DESC);
CREATE INDEX IF NOT EXISTS idx_scrobbles_artist ON scrobbles(artist COLLATE NOCASE);

CREATE TABLE IF NOT EXISTS track_tags (
    artist TEXT NOT NULL,
    track TEXT NOT NULL,
    tag TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (artist COLLATE NOCASE, track COLLATE NOCASE, tag COLLATE NOCASE)
);
CREATE INDEX IF NOT EXISTS idx_track_tags_tag ON track_tags(tag COLLATE NOCASE);
"""


@dataclass(frozen=True)
class ScrobbleRecord:
    id: int
    artist: str
    track: str
    album: str | None
    played_at: datetime
    created_at: datetime


@dataclass(frozen=True)
class TrackTagRecord:
    artist: str
    track: str
    tag: str
    created_at: datetime


class ScrobbleRepository(Protocol):
    def add(
        self,
        *,
        artist: str,
        track: str,
        played_at: datetime,
        album: str | None = None,
    ) -> tuple[ScrobbleRecord, bool]: ...

    def list_recent(self, *, limit: int = 20) -> list[ScrobbleRecord]: ...


class TrackTagRepository(Protocol):
    def add_tag(
        self,
        *,
        artist: str,
        track: str,
        tag: str,
    ) -> tuple[TrackTagRecord, bool]: ...

    def remove_tag(self, *, artist: str, track: str, tag: str) -> bool: ...

    def list_tags_for_track(self, *, artist: str, track: str) -> list[TrackTagRecord]: ...

    def list_tracks_by_tag(self, *, tag: str, limit: int = 50) -> list[TrackTagRecord]: ...


def _to_utc_iso(dt: datetime) -> str:
    utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return utc_dt.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def _row_to_record(row: sqlite3.Row) -> ScrobbleRecord:
    return ScrobbleRecord(
        id=int(row["id"]),
        artist=str(row["artist"]),
        track=str(row["track"]),
        album=str(row["album"]) if row["album"] is not None else None,
        played_at=_parse_utc_iso(str(row["played_at"])),
        created_at=_parse_utc_iso(str(row["created_at"])),
    )


class SqliteScrobbleRepository:
    """SQLite-backed persistence for music scrobbles."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.executescript(_SCHEMA_SQL)

    def add(
        self,
        *,
        artist: str,
        track: str,
        played_at: datetime,
        album: str | None = None,
    ) -> tuple[ScrobbleRecord, bool]:
        played_iso = _to_utc_iso(played_at)
        created_iso = _to_utc_iso(datetime.now(UTC))

        with sqlite_connection(self._db_path) as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO scrobbles (artist, track, album, played_at, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (artist, track, album, played_iso, created_iso),
            )
            created = cur.rowcount > 0
            if created and cur.lastrowid is not None:
                row = conn.execute(
                    "SELECT id, artist, track, album, played_at, created_at "
                    "FROM scrobbles WHERE id = ?",
                    (cur.lastrowid,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, artist, track, album, played_at, created_at
                    FROM scrobbles
                    WHERE artist = ? COLLATE NOCASE
                      AND track = ? COLLATE NOCASE
                      AND played_at = ?
                    """,
                    (artist, track, played_iso),
                ).fetchone()

        return _row_to_record(row), created

    def list_recent(self, *, limit: int = 20) -> list[ScrobbleRecord]:
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, artist, track, album, played_at, created_at
                FROM scrobbles
                ORDER BY played_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def list_window(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 1000,
    ) -> list[ScrobbleRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if since is not None:
            clauses.append("played_at >= ?")
            params.append(_to_utc_iso(since))
        if until is not None:
            clauses.append("played_at <= ?")
            params.append(_to_utc_iso(until))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT id, artist, track, album, played_at, created_at
                FROM scrobbles
                {where}
                ORDER BY played_at DESC, id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def get_artist_play_counts(self) -> dict[str, int]:
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT LOWER(TRIM(artist)) AS artist_key, COUNT(*) AS cnt
                FROM scrobbles
                GROUP BY LOWER(TRIM(artist))
                """
            ).fetchall()
        return {str(row["artist_key"]): int(row["cnt"]) for row in rows}

    def get_played_track_keys(
        self, *, since: datetime | None = None
    ) -> set[tuple[str, str]]:
        with sqlite_connection(self._db_path) as conn:
            if since is not None:
                rows = conn.execute(
                    """
                    SELECT DISTINCT LOWER(TRIM(artist)) AS artist_key,
                                    LOWER(TRIM(track)) AS track_key
                    FROM scrobbles
                    WHERE played_at >= ?
                    """,
                    (_to_utc_iso(since),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT DISTINCT LOWER(TRIM(artist)) AS artist_key,
                                    LOWER(TRIM(track)) AS track_key
                    FROM scrobbles
                    """
                ).fetchall()
        return {(str(row["artist_key"]), str(row["track_key"])) for row in rows}


def _row_to_tag_record(row: sqlite3.Row) -> TrackTagRecord:
    return TrackTagRecord(
        artist=str(row["artist"]),
        track=str(row["track"]),
        tag=str(row["tag"]),
        created_at=_parse_utc_iso(str(row["created_at"])),
    )


class SqliteTrackTagRepository:
    """SQLite-backed persistence for track tags (including 'liked')."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite_connection(self._db_path) as conn:
            conn.executescript(_SCHEMA_SQL)

    def add_tag(
        self,
        *,
        artist: str,
        track: str,
        tag: str,
    ) -> tuple[TrackTagRecord, bool]:
        created_iso = _to_utc_iso(datetime.now(UTC))
        with sqlite_connection(self._db_path) as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO track_tags (artist, track, tag, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (artist, track, tag, created_iso),
            )
            created = cur.rowcount > 0
            row = conn.execute(
                """
                SELECT artist, track, tag, created_at
                FROM track_tags
                WHERE artist = ? COLLATE NOCASE
                  AND track = ? COLLATE NOCASE
                  AND tag = ? COLLATE NOCASE
                """,
                (artist, track, tag),
            ).fetchone()
        return _row_to_tag_record(row), created

    def remove_tag(self, *, artist: str, track: str, tag: str) -> bool:
        with sqlite_connection(self._db_path) as conn:
            cur = conn.execute(
                """
                DELETE FROM track_tags
                WHERE artist = ? COLLATE NOCASE
                  AND track = ? COLLATE NOCASE
                  AND tag = ? COLLATE NOCASE
                """,
                (artist, track, tag),
            )
        return cur.rowcount > 0

    def list_tags_for_track(self, *, artist: str, track: str) -> list[TrackTagRecord]:
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT artist, track, tag, created_at
                FROM track_tags
                WHERE artist = ? COLLATE NOCASE
                  AND track = ? COLLATE NOCASE
                ORDER BY created_at DESC, tag ASC
                """,
                (artist, track),
            ).fetchall()
        return [_row_to_tag_record(row) for row in rows]

    def list_tracks_by_tag(self, *, tag: str, limit: int = 50) -> list[TrackTagRecord]:
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT artist, track, tag, created_at
                FROM track_tags
                WHERE tag = ? COLLATE NOCASE
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (tag, limit),
            ).fetchall()
        return [_row_to_tag_record(row) for row in rows]

    def list_tracks_by_tags(
        self, *, tags: Sequence[str], limit: int = 500
    ) -> list[TrackTagRecord]:
        clean = [t.strip().lower() for t in tags if t.strip()]
        if not clean:
            return []
        placeholders = ",".join("?" for _ in clean)
        with sqlite_connection(self._db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT artist, track, tag, created_at
                FROM track_tags
                WHERE LOWER(tag) IN ({placeholders})
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (*clean, limit),
            ).fetchall()
        return [_row_to_tag_record(row) for row in rows]
