from servertools.core.exceptions import DomainError
from servertools.domains.music.repository import TrackTagRecord, TrackTagRepository

LIKED_TAG = "liked"


class TrackTagService:
    """HTTP-agnostic business logic for tagging tracks (including 'liked')."""

    def __init__(self, repository: TrackTagRepository) -> None:
        self._repo = repository

    @staticmethod
    def _clean_required(value: str, field: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise DomainError(f"{field} cannot be empty")
        return cleaned

    def add_tag(self, *, artist: str, track: str, tag: str) -> tuple[TrackTagRecord, bool]:
        clean_artist = self._clean_required(artist, "Artist name")
        clean_track = self._clean_required(track, "Track name")
        clean_tag = self._clean_required(tag, "Tag").lower()
        return self._repo.add_tag(artist=clean_artist, track=clean_track, tag=clean_tag)

    def remove_tag(self, *, artist: str, track: str, tag: str) -> bool:
        clean_artist = self._clean_required(artist, "Artist name")
        clean_track = self._clean_required(track, "Track name")
        clean_tag = self._clean_required(tag, "Tag").lower()
        return self._repo.remove_tag(artist=clean_artist, track=clean_track, tag=clean_tag)

    def set_loved(self, *, artist: str, track: str, is_loved: bool) -> bool:
        """Apply a loved/unloved toggle (returns True if state changed)."""
        if is_loved:
            _, created = self.add_tag(artist=artist, track=track, tag=LIKED_TAG)
            return created
        return self.remove_tag(artist=artist, track=track, tag=LIKED_TAG)

    def list_tags_for_track(self, *, artist: str, track: str) -> list[TrackTagRecord]:
        clean_artist = self._clean_required(artist, "Artist name")
        clean_track = self._clean_required(track, "Track name")
        return self._repo.list_tags_for_track(artist=clean_artist, track=clean_track)

    def list_tracks_by_tag(self, *, tag: str, limit: int = 50) -> list[TrackTagRecord]:
        clean_tag = self._clean_required(tag, "Tag").lower()
        return self._repo.list_tracks_by_tag(tag=clean_tag, limit=limit)
