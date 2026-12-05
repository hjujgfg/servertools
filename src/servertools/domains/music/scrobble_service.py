from dataclasses import dataclass
from datetime import UTC, datetime

from servertools.core.exceptions import DomainError
from servertools.domains.music.repository import ScrobbleRecord, ScrobbleRepository


@dataclass(frozen=True)
class ScrobbleInput:
    artist: str
    track: str
    played_at: datetime | None = None
    album: str | None = None


class ScrobbleService:
    """HTTP-agnostic business logic for storing and querying scrobbles."""

    def __init__(self, repository: ScrobbleRepository) -> None:
        self._repo = repository

    def record(
        self,
        *,
        artist: str,
        track: str,
        played_at: datetime | None = None,
        album: str | None = None,
    ) -> tuple[ScrobbleRecord, bool]:
        clean_artist = artist.strip()
        clean_track = track.strip()
        if not clean_artist:
            raise DomainError("Artist name cannot be empty")
        if not clean_track:
            raise DomainError("Track name cannot be empty")

        clean_album = album.strip() if album and album.strip() else None
        ts = played_at if played_at is not None else datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        else:
            ts = ts.astimezone(UTC)

        return self._repo.add(
            artist=clean_artist,
            track=clean_track,
            played_at=ts,
            album=clean_album,
        )

    def record_batch(self, items: list[ScrobbleInput]) -> list[tuple[ScrobbleRecord, bool]]:
        if not items:
            raise DomainError("Scrobble payload cannot be empty")
        return [
            self.record(
                artist=item.artist,
                track=item.track,
                played_at=item.played_at,
                album=item.album,
            )
            for item in items
        ]

    def list_recent(self, *, limit: int = 20) -> list[ScrobbleRecord]:
        return self._repo.list_recent(limit=limit)
