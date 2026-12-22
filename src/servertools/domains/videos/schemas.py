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
DiscoverySourceKind = Literal["subreddit", "seed_channel", "search_query", "hn"]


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
