from collections.abc import AsyncIterator
from typing import Annotated, cast

import httpx
from fastapi import APIRouter, Depends, Query

from servertools.core.config import Settings, get_settings
from servertools.core.llm import DeepInfraClient
from servertools.domains.videos.clients import YouTubeDataClient
from servertools.domains.videos.repository import (
    FeedQuery,
    SqliteVideoRepository,
    VideoWithContext,
)
from servertools.domains.videos.schemas import (
    ChannelTrustState,
    ExperienceMode,
    FeedbackState,
    LengthBucket,
    VideoChannelResponse,
    VideoFeedbackRequest,
    VideoFeedbackResponse,
    VideoFeedbackSummaryResponse,
    VideoFeedResponse,
    VideoInspectRequest,
    VideoResponse,
    VideoStatus,
)
from servertools.domains.videos.service import VideoDiscoveryService

router = APIRouter(prefix="/videos", tags=["videos"])


async def get_video_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[VideoDiscoveryService]:
    repo = SqliteVideoRepository(settings.db_path)
    async with httpx.AsyncClient(timeout=20.0) as http_client:
        yt_client = YouTubeDataClient(api_key=settings.youtube_api_key, http_client=http_client)
        llm_client = DeepInfraClient(
            api_key=settings.deepinfra_api_key,
            model=settings.deepinfra_model,
            http_client=http_client,
        )
        yield VideoDiscoveryService(
            repository=repo,
            youtube_client=yt_client,
            llm_client=llm_client,
            preferred_languages=settings.preferred_video_languages,
        )


def _to_video_response(item: VideoWithContext) -> VideoResponse:
    v = item.video
    c = item.channel
    fb = item.feedback
    return VideoResponse(
        video_id=v.video_id,
        channel_id=v.channel_id,
        channel=VideoChannelResponse(
            channel_id=c.channel_id,
            name=c.name,
            subscriber_count=c.subscriber_count,
            video_count=c.video_count,
            trust_state=cast(ChannelTrustState, c.trust_state),
            avg_craft_score=c.avg_craft_score,
        ),
        title=v.title,
        url=v.url,
        thumbnail_url=v.thumbnail_url,
        published_at=v.published_at.isoformat(),
        duration_seconds=v.duration_seconds,
        length_bucket=cast(LengthBucket, v.length_bucket),
        language=v.language,
        views=v.views,
        likes=v.likes,
        comments=v.comments,
        breakout_ratio=v.breakout_ratio,
        like_ratio=v.like_ratio,
        comment_ratio=v.comment_ratio,
        pre_score=v.pre_score,
        craft_score=v.craft_score,
        experience_mode=cast(ExperienceMode, v.experience_mode) if v.experience_mode else None,
        topics=list(v.topics),
        slop_flags=list(v.slop_flags),
        pitch=v.pitch,
        why_notable=v.why_notable,
        discovered_via=v.discovered_via,
        status=cast(VideoStatus, v.status),
        discovered_at=v.discovered_at.isoformat(),
        scored_at=v.scored_at.isoformat() if v.scored_at else None,
        feedback=(
            VideoFeedbackSummaryResponse(
                state=cast(FeedbackState, fb.state),
                note=fb.note,
                updated_at=fb.updated_at.isoformat(),
            )
            if fb is not None
            else None
        ),
    )


@router.post(
    "/inspect",
    response_model=VideoResponse,
    response_model_exclude_none=True,
)
async def inspect_video(
    body: VideoInspectRequest,
    service: Annotated[VideoDiscoveryService, Depends(get_video_service)],
) -> VideoResponse:
    result = await service.inspect_video(
        body.url_or_id,
        force_rescore=body.force_rescore,
    )
    return _to_video_response(result)


@router.get(
    "/feed",
    response_model=VideoFeedResponse,
    response_model_exclude_none=True,
)
def get_video_feed(
    service: Annotated[VideoDiscoveryService, Depends(get_video_service)],
    topic: Annotated[str | None, Query(description="Filter by normalized topic tag")] = None,
    language: Annotated[
        str | None,
        Query(description="Comma-separated ISO 639-1 language codes (e.g. 'en' or 'en,ru')"),
    ] = None,
    length_bucket: Annotated[
        LengthBucket | None,
        Query(description="Filter by length bucket (bite, mealtime, deep_dive, feature)"),
    ] = None,
    experience_mode: Annotated[
        ExperienceMode | None,
        Query(description="Filter by experience mode (visual, listening, hybrid)"),
    ] = None,
    min_craft_score: Annotated[
        float | None,
        Query(ge=0.0, le=10.0, description="Minimum LLM craft score"),
    ] = None,
    min_breakout_ratio: Annotated[
        float | None,
        Query(ge=0.0, description="Minimum views/subscribers breakout ratio"),
    ] = None,
    unwatched_only: Annotated[
        bool,
        Query(description="Exclude watched, loved, slop, and dismissed videos"),
    ] = True,
    unknown_channels_only: Annotated[
        bool,
        Query(description="Only include videos from newly discovered (non-seed/trusted) channels"),
    ] = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> VideoFeedResponse:
    languages = (
        tuple(lang.strip().lower() for lang in language.split(",") if lang.strip())
        if language
        else ()
    )
    items, total = service.get_feed(
        FeedQuery(
            topic=topic,
            languages=languages,
            length_bucket=length_bucket,
            experience_mode=experience_mode,
            min_craft_score=min_craft_score,
            min_breakout_ratio=min_breakout_ratio,
            unwatched_only=unwatched_only,
            unknown_channels_only=unknown_channels_only,
            limit=limit,
            offset=offset,
        )
    )
    return VideoFeedResponse(
        items=[_to_video_response(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/{video_id}/feedback",
    response_model=VideoFeedbackResponse,
    response_model_exclude_none=True,
)
def post_video_feedback(
    video_id: str,
    body: VideoFeedbackRequest,
    service: Annotated[VideoDiscoveryService, Depends(get_video_service)],
) -> VideoFeedbackResponse:
    outcome = service.record_feedback(
        video_id=video_id,
        state=body.state,
        note=body.note,
    )
    return VideoFeedbackResponse(
        video_id=outcome.record.video_id,
        state=cast(FeedbackState, outcome.record.state),
        note=outcome.record.note,
        updated_at=outcome.record.updated_at.isoformat(),
        channel_trust_state=cast(ChannelTrustState, outcome.channel_trust_state),
        channel_auto_blocked=outcome.channel_auto_blocked,
    )
