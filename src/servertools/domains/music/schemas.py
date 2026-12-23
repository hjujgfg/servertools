from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

VerdictLiteral = Literal["human", "suspect", "ai_slop"]
VerdictSourceLiteral = Literal["provenance_rules", "llm", "manual", "blocklist"]


class ArtistVerdictResponse(BaseModel):
    artist: str
    artist_key: str
    mbid: str | None = None
    verdict: VerdictLiteral
    confidence: float
    source: VerdictSourceLiteral
    signals: dict[str, Any]
    reason: str | None = None
    cached: bool | None = None
    updated_at: str


class ArtistVerdictOverrideRequest(BaseModel):
    artist: str = Field(min_length=1)
    verdict: VerdictLiteral
    reason: str | None = None
    mbid: str | None = None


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


class TrackTagCreateRequest(BaseModel):
    artist: str = Field(min_length=1)
    track: str = Field(min_length=1)
    tag: str = Field(min_length=1)


class TrackTagResponse(BaseModel):
    artist: str
    track: str
    tag: str
    created_at: str
    created: bool | None = None


class TrackTagDeleteResponse(BaseModel):
    deleted: bool


class WebScrobblerTrackFields(BaseModel):
    model_config = ConfigDict(extra="allow")

    artist: str | None = None
    track: str | None = None
    album: str | None = None


class WebScrobblerSongMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    startTimestamp: int | float | None = None


class WebScrobblerSong(BaseModel):
    model_config = ConfigDict(extra="allow")

    processed: WebScrobblerTrackFields | None = None
    parsed: WebScrobblerTrackFields | None = None
    metadata: WebScrobblerSongMetadata | None = None


class WebScrobblerWebhookData(BaseModel):
    model_config = ConfigDict(extra="allow")

    song: WebScrobblerSong | None = None
    songs: list[WebScrobblerSong] | None = None
    isLoved: bool | None = None
    currentlyPlaying: bool | None = None


class WebScrobblerWebhookRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    eventName: str
    time: int | float | None = None
    data: WebScrobblerWebhookData = Field(default_factory=WebScrobblerWebhookData)


class WebScrobblerWebhookResponse(BaseModel):
    status: str
    event: str
    processed: int = 0
