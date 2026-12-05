import sqlite3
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
"""


@dataclass(frozen=True)
class ScrobbleRecord:
    id: int
    artist: str
    track: str
    album: str | None
    played_at: datetime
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
