from typing import Literal

from pydantic import BaseModel, Field

ExperienceMode = Literal["visual", "listening", "hybrid"]
LengthBucket = Literal["bite", "mealtime", "deep_dive", "feature"]
VideoStatus = Literal["candidate", "scored", "rejected"]
ChannelTrustState = Literal["seed", "trusted", "discovered", "blocked"]
FeedbackState = Literal["watched", "loved", "slop", "dismissed", "saved"]
SlopFlag = Literal[
    "ai_voice_suspected",
    "wiki_paraphrase",
    "clickbait_mismatch",
    "rage_bait",
    "listicle_filler",
    "content_farm",
]
DiscoverySourceKind = Literal["lemmy", "lobsters", "seed_channel", "search_query", "hn"]


class VideoInspectRequest(BaseModel):
    url_or_id: str = Field(
        ...,
        min_length=1,
        description="YouTube watch URL, short URL, or 11-character video ID",
    )
    force_rescore: bool = Field(
        default=False,
        description=(
            "Re-fetch metadata/comments and re-run LLM craft scoring even if already scored"
        ),
    )


class VideoFeedbackRequest(BaseModel):
    state: FeedbackState = Field(..., description="Feedback state for this video")
    note: str | None = Field(
        default=None,
        max_length=500,
        description="Optional short note explaining the feedback",
    )


class VideoChannelResponse(BaseModel):
    channel_id: str
    name: str
    subscriber_count: int | None = None
    video_count: int | None = None
    trust_state: ChannelTrustState
    avg_craft_score: float | None = None


class VideoFeedbackSummaryResponse(BaseModel):
    state: FeedbackState
    note: str | None = None
    updated_at: str


class VideoResponse(BaseModel):
    video_id: str
    channel_id: str
    channel: VideoChannelResponse
    title: str
    url: str
    thumbnail_url: str | None = None
    published_at: str
    duration_seconds: int
    length_bucket: LengthBucket
    language: str | None = None
    views: int
    likes: int
    comments: int
    breakout_ratio: float | None = None
    like_ratio: float | None = None
    comment_ratio: float | None = None
    pre_score: float
    craft_score: float | None = None
    experience_mode: ExperienceMode | None = None
    topics: list[str] = Field(default_factory=list)
    slop_flags: list[str] = Field(default_factory=list)
    pitch: str | None = None
    why_notable: str | None = None
    discovered_via: str
    status: VideoStatus
    discovered_at: str
    scored_at: str | None = None
    feedback: VideoFeedbackSummaryResponse | None = None


class VideoFeedResponse(BaseModel):
    items: list[VideoResponse]
    total: int
    limit: int
    offset: int


class VideoFeedbackResponse(BaseModel):
    video_id: str
    state: FeedbackState
    note: str | None = None
    updated_at: str
    channel_trust_state: ChannelTrustState
    channel_auto_blocked: bool = False


class DiscoverySourceCreateRequest(BaseModel):
    kind: DiscoverySourceKind
    value: str = Field(..., min_length=1, max_length=200)
    enabled: bool = True


class DiscoverySourceResponse(BaseModel):
    id: int
    kind: DiscoverySourceKind
    value: str
    enabled: bool
    last_polled_at: str | None = None
    created: bool | None = None


class DiscoverySourceDeleteResponse(BaseModel):
    deleted: bool


class DiscoverySourceSeedResponse(BaseModel):
    added: int


class VideoSyncRequest(BaseModel):
    max_quota_units: int | None = Field(
        default=None,
        ge=1,
        le=10000,
        description="Optional per-run YouTube quota cap (still bounded by daily budget)",
    )
    max_llm_judgements: int | None = Field(
        default=None,
        ge=0,
        le=200,
        description="Optional per-run LLM craft-judgement cap (still bounded by daily limit)",
    )
    max_search_probes: int | None = Field(
        default=None,
        ge=0,
        le=50,
        description="Optional cap on rotating YouTube search.list probes (100 quota units each)",
    )


class VideoSyncResponse(BaseModel):
    run_id: int
    started_at: str
    finished_at: str
    sources_polled: int
    search_probes_run: int = 0
    hops_expanded: int = 0
    source_errors: list[str] = Field(default_factory=list)
    candidates_found: int
    new_candidates: int
    stage1_passed: int
    videos_scored: int
    backlog_scored: int = 0
    videos_rejected: int
    youtube_quota_used: int
    error: str | None = None


class TopicCountResponse(BaseModel):
    topic: str
    count: int


class DiscoveryRunResponse(BaseModel):
    id: int
    started_at: str
    finished_at: str | None = None
    candidates_found: int
    videos_scored: int
    youtube_quota_used: int
    error: str | None = None


class VideoStatsResponse(BaseModel):
    quota_used_today: int
    daily_quota_budget: int
    videos_scored_today: int
    daily_llm_limit: int
    total_scored_videos: int
    total_rejected_videos: int
    total_channels: int
    blocked_channels: int
    top_topics: list[TopicCountResponse] = Field(default_factory=list)
    last_run: DiscoveryRunResponse | None = None
