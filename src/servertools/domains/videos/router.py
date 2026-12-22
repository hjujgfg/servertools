from collections.abc import AsyncIterator
from typing import Annotated, cast

import httpx
from fastapi import APIRouter, Body, Depends, Query

from servertools.core.config import Settings, get_settings
from servertools.core.llm import DeepInfraClient
from servertools.domains.videos.clients import (
    HnDiscoveryClient,
    LemmyDiscoveryClient,
    LobstersDiscoveryClient,
    YouTubeDataClient,
    YouTubeRssClient,
)
from servertools.domains.videos.repository import (
    DiscoveryRunRecord,
    DiscoverySourceRecord,
    FeedQuery,
    SqliteVideoRepository,
    VideoWithContext,
)
from servertools.domains.videos.schemas import (
    ChannelTrustState,
    DiscoveryRunResponse,
    DiscoverySourceCreateRequest,
    DiscoverySourceDeleteResponse,
    DiscoverySourceKind,
    DiscoverySourceResponse,
    DiscoverySourceSeedResponse,
    ExperienceMode,
    FeedbackState,
    LengthBucket,
    TopicCountResponse,
    VideoChannelResponse,
    VideoFeedbackRequest,
    VideoFeedbackResponse,
    VideoFeedbackSummaryResponse,
    VideoFeedResponse,
    VideoInspectRequest,
    VideoResponse,
    VideoStatsResponse,
    VideoStatus,
    VideoSyncRequest,
    VideoSyncResponse,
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
        rss_client = YouTubeRssClient(http_client=http_client)
        lemmy_client = LemmyDiscoveryClient(http_client=http_client)
        lobsters_client = LobstersDiscoveryClient(http_client=http_client)
        hn_client = HnDiscoveryClient(http_client=http_client)
        yield VideoDiscoveryService(
            repository=repo,
            youtube_client=yt_client,
            llm_client=llm_client,
            rss_client=rss_client,
            lemmy_client=lemmy_client,
            lobsters_client=lobsters_client,
            hn_client=hn_client,
            preferred_languages=settings.preferred_video_languages,
            min_duration_seconds=settings.videos_min_duration_seconds,
            daily_quota_budget=settings.videos_daily_quota_budget,
            daily_llm_limit=settings.videos_daily_llm_limit,
            max_search_probes_per_sync=settings.videos_max_search_probes_per_sync,
        )


def _parse_languages(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(lang.strip().lower() for lang in raw.split(",") if lang.strip())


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


def _to_source_response(
    record: DiscoverySourceRecord, *, created: bool | None = None
) -> DiscoverySourceResponse:
    return DiscoverySourceResponse(
        id=record.id,
        kind=cast(DiscoverySourceKind, record.kind),
        value=record.value,
        enabled=record.enabled,
        last_polled_at=record.last_polled_at.isoformat() if record.last_polled_at else None,
        created=created,
    )


def _to_run_response(record: DiscoveryRunRecord) -> DiscoveryRunResponse:
    return DiscoveryRunResponse(
        id=record.id,
        started_at=record.started_at.isoformat(),
        finished_at=record.finished_at.isoformat() if record.finished_at else None,
        candidates_found=record.candidates_found,
        videos_scored=record.videos_scored,
        youtube_quota_used=record.youtube_quota_used,
        error=record.error,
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
    items, total = service.get_feed(
        FeedQuery(
            topic=topic,
            languages=_parse_languages(language),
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


@router.get(
    "/pick",
    response_model=VideoResponse,
    response_model_exclude_none=True,
)
def pick_curated_video(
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
    unknown_channels_only: Annotated[
        bool,
        Query(description="Only pick from newly discovered (non-seed/trusted) channels"),
    ] = False,
) -> VideoResponse:
    picked = service.pick_video(
        topic=topic,
        languages=_parse_languages(language),
        length_bucket=length_bucket,
        experience_mode=experience_mode,
        min_craft_score=min_craft_score,
        unknown_channels_only=unknown_channels_only,
    )
    return _to_video_response(picked)


@router.get(
    "/gems",
    response_model=VideoFeedResponse,
    response_model_exclude_none=True,
)
def get_hidden_gems(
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
        float,
        Query(ge=0.0, le=10.0, description="Minimum craft score for hidden gems"),
    ] = 7.5,
    min_breakout_ratio: Annotated[
        float,
        Query(ge=0.0, description="Minimum views/subscribers breakout ratio"),
    ] = 3.0,
    max_subscribers: Annotated[
        int | None,
        Query(ge=0, description="Maximum channel subscriber count (smaller channels)"),
    ] = 250_000,
    unwatched_only: Annotated[
        bool,
        Query(description="Exclude watched, loved, slop, and dismissed videos"),
    ] = True,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> VideoFeedResponse:
    items, total = service.get_gems(
        topic=topic,
        languages=_parse_languages(language),
        length_bucket=length_bucket,
        experience_mode=experience_mode,
        min_craft_score=min_craft_score,
        min_breakout_ratio=min_breakout_ratio,
        max_subscribers=max_subscribers,
        unwatched_only=unwatched_only,
        limit=limit,
        offset=offset,
    )
    return VideoFeedResponse(
        items=[_to_video_response(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/sources",
    response_model=list[DiscoverySourceResponse],
    response_model_exclude_none=True,
)
def list_discovery_sources(
    service: Annotated[VideoDiscoveryService, Depends(get_video_service)],
    enabled_only: Annotated[bool, Query(description="Only return enabled sources")] = False,
) -> list[DiscoverySourceResponse]:
    sources = service.list_sources(enabled_only=enabled_only, seed_defaults_if_empty=True)
    return [_to_source_response(src) for src in sources]


@router.post(
    "/sources",
    response_model=DiscoverySourceResponse,
    response_model_exclude_none=True,
)
def add_discovery_source(
    body: DiscoverySourceCreateRequest,
    service: Annotated[VideoDiscoveryService, Depends(get_video_service)],
) -> DiscoverySourceResponse:
    record, created = service.add_source(kind=body.kind, value=body.value, enabled=body.enabled)
    return _to_source_response(record, created=created)


@router.post(
    "/sources/seed",
    response_model=DiscoverySourceSeedResponse,
)
def seed_default_discovery_sources(
    service: Annotated[VideoDiscoveryService, Depends(get_video_service)],
) -> DiscoverySourceSeedResponse:
    added = service.seed_default_sources()
    return DiscoverySourceSeedResponse(added=added)


@router.delete(
    "/sources/{source_id}",
    response_model=DiscoverySourceDeleteResponse,
)
def delete_discovery_source(
    source_id: int,
    service: Annotated[VideoDiscoveryService, Depends(get_video_service)],
) -> DiscoverySourceDeleteResponse:
    deleted = service.delete_source(source_id)
    return DiscoverySourceDeleteResponse(deleted=deleted)


@router.post(
    "/sync",
    response_model=VideoSyncResponse,
    response_model_exclude_none=True,
)
async def trigger_video_sync(
    service: Annotated[VideoDiscoveryService, Depends(get_video_service)],
    body: Annotated[VideoSyncRequest | None, Body()] = None,
) -> VideoSyncResponse:
    req = body or VideoSyncRequest()
    outcome = await service.sync(
        max_quota_units=req.max_quota_units,
        max_llm_judgements=req.max_llm_judgements,
        max_search_probes=req.max_search_probes,
    )
    return VideoSyncResponse(
        run_id=outcome.run_id,
        started_at=outcome.started_at.isoformat(),
        finished_at=outcome.finished_at.isoformat(),
        sources_polled=outcome.sources_polled,
        search_probes_run=outcome.search_probes_run,
        hops_expanded=outcome.hops_expanded,
        source_errors=list(outcome.source_errors),
        candidates_found=outcome.candidates_found,
        new_candidates=outcome.new_candidates,
        stage1_passed=outcome.stage1_passed,
        videos_scored=outcome.videos_scored,
        backlog_scored=outcome.backlog_scored,
        videos_rejected=outcome.videos_rejected,
        youtube_quota_used=outcome.youtube_quota_used,
        error=outcome.error,
    )


@router.get(
    "/stats",
    response_model=VideoStatsResponse,
    response_model_exclude_none=True,
)
def get_video_stats(
    service: Annotated[VideoDiscoveryService, Depends(get_video_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> VideoStatsResponse:
    snapshot = service.get_stats()
    return VideoStatsResponse(
        quota_used_today=snapshot.quota_used_today,
        daily_quota_budget=settings.videos_daily_quota_budget,
        videos_scored_today=snapshot.videos_scored_today,
        daily_llm_limit=settings.videos_daily_llm_limit,
        total_scored_videos=snapshot.total_scored_videos,
        total_rejected_videos=snapshot.total_rejected_videos,
        total_channels=snapshot.total_channels,
        blocked_channels=snapshot.blocked_channels,
        top_topics=[
            TopicCountResponse(topic=topic, count=count) for topic, count in snapshot.top_topics
        ],
        last_run=_to_run_response(snapshot.last_run) if snapshot.last_run else None,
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
