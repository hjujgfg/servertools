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


BucketLiteral = Literal["anchor", "close_orbit", "outer_orbit", "bridge_wildcard"]


class MixProfileUpsertRequest(BaseModel):
    name: str = Field(min_length=1)
    target_size: int = Field(default=16, ge=4, le=50)
    adventurousness: float = Field(default=0.5, ge=0.0, le=1.0)
    bucket_weights: dict[BucketLiteral, float] | None = None
    seed_source: str = "recent_scrobbles"
    seed_lookback_days: int = Field(default=30, ge=1, le=3650)
    cooldown_days: int = Field(default=45, ge=0, le=365)
    context_prompt: str | None = None
    include_tags: list[str] = Field(default_factory=list)
    exclude_tags: list[str] = Field(default_factory=list)
    youtube_playlist_id: str | None = None


class MixProfileResponse(BaseModel):
    slug: str
    name: str
    target_size: int
    adventurousness: float
    bucket_weights: dict[str, float]
    seed_source: str
    seed_lookback_days: int
    cooldown_days: int
    context_prompt: str | None = None
    include_tags: list[str]
    exclude_tags: list[str]
    youtube_playlist_id: str | None = None
    updated_at: str | None = None


class MixGenerateRequest(BaseModel):
    profile: str = "daily"
    seed_artist: str | None = None
    tag: str | None = None
    adventurousness: float | None = Field(default=None, ge=0.0, le=1.0)
    size: int | None = Field(default=None, ge=4, le=50)
    resolve_youtube: bool = False
    sync_youtube: bool = False


class MixItemResponse(BaseModel):
    position: int
    artist: str
    track: str
    bucket: BucketLiteral
    artist_mbid: str | None = None
    recording_mbid: str | None = None
    youtube_video_id: str | None = None
    bridge_strategy: str | None = None
    bridge_genre: str | None = None
    reason: str | None = None
    trace: list[str] | None = None
    outcome: str | None = None


class MixResponse(BaseModel):
    id: int
    profile_slug: str
    mix_date: str
    title: str
    description: str
    seed: dict[str, Any]
    adventurousness: float
    youtube_playlist_id: str | None = None
    queue_url: str | None = None
    synced_at: str | None = None
    created_at: str
    bucket_counts: dict[str, int]
    items: list[MixItemResponse]


class MixQueueUrlResponse(BaseModel):
    mix_id: int
    queue_url: str | None = None
    video_ids: list[str]
    resolved_count: int
    total_count: int
    unresolved_tracks: list[str]


class MixYouTubeSyncRequest(BaseModel):
    playlist_id: str | None = None
    privacy: Literal["private", "unlisted", "public"] | None = None
    force_refresh: bool = False


class MixYouTubeSyncResponse(BaseModel):
    mix_id: int
    playlist_id: str
    playlist_url: str
    yt_music_url: str
    queue_url: str | None = None
    created_playlist: bool
    tracks_removed: int
    tracks_added: int
    tracks_unresolved: int
    unresolved_tracks: list[str]
    synced_at: str


class BridgeStatResponse(BaseModel):
    bridge_strategy: str
    bridge_genre: str
    shown_count: int
    played_count: int
    loved_count: int
    skipped_count: int
    updated_at: str


class FeedbackReconcileRequest(BaseModel):
    lookback_days: int = Field(default=30, ge=1, le=365)
    profile: str | None = None
    match_window_days: int = Field(default=7, ge=1, le=60)


class FeedbackReconcileResponse(BaseModel):
    mixes_scanned: int
    items_scanned: int
    items_updated: int
    played_count: int
    loved_count: int
    skipped_count: int
    ai_slop_count: int
    verdicts_flagged_ai_slop: int
    bridge_stats: list[BridgeStatResponse]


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
