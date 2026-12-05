from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TrackRecommendation(BaseModel):
    name: str
    url: str | None = None


class MusicRecommendationResponse(BaseModel):
    artist: str
    artist_url: str | None = None
    track: TrackRecommendation | None = None
    bio: str
    tags: list[str]
    trace: list[str] | None = None
    date: str | None = None


class ScrobbleCreateRequest(BaseModel):
    artist: str = Field(min_length=1)
    track: str = Field(min_length=1)
    album: str | None = None
    timestamp: datetime | None = Field(
        default=None,
        description="ISO-8601 timestamp or Unix epoch seconds (defaults to current UTC time)",
    )

    @field_validator("timestamp", mode="before")
    @classmethod
    def _parse_timestamp(cls, value: object) -> object:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, tz=UTC)
        return value


class ScrobbleResponse(BaseModel):
    id: int
    artist: str
    track: str
    album: str | None = None
    played_at: str
    created: bool | None = None


class ListenBrainzTrackMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    artist_name: str = Field(min_length=1)
    track_name: str = Field(min_length=1)
    release_name: str | None = None


class ListenBrainzListen(BaseModel):
    model_config = ConfigDict(extra="allow")

    listened_at: int | None = None
    track_metadata: ListenBrainzTrackMetadata


class ListenBrainzSubmitRequest(BaseModel):
    listen_type: Literal["single", "import", "playing_now"]
    payload: list[ListenBrainzListen]


class ListenBrainzValidateTokenResponse(BaseModel):
    code: int = 200
    message: str
    valid: bool
    user_name: str | None = None


class ListenBrainzSubmitResponse(BaseModel):
    status: str = "ok"
