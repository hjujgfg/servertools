from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Query

from servertools.core.config import Settings, get_settings
from servertools.domains.music.client import LastFmClient
from servertools.domains.music.schemas import MusicRecommendationResponse, TrackRecommendation
from servertools.domains.music.service import (
    DailyCache,
    MusicRecommendation,
    MusicRecommendationService,
)

router = APIRouter(prefix="/music", tags=["music"])

_daily_cache: DailyCache = {}


def _to_response(rec: MusicRecommendation) -> MusicRecommendationResponse:
    track = TrackRecommendation(name=rec.track.name, url=rec.track.url) if rec.track else None
    return MusicRecommendationResponse(
        artist=rec.artist,
        artist_url=rec.artist_url,
        track=track,
        bio=rec.bio,
        tags=rec.tags,
        trace=rec.trace,
        date=rec.recommended_date.isoformat() if rec.recommended_date else None,
    )


async def get_music_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[MusicRecommendationService]:
    async with httpx.AsyncClient(timeout=10.0) as http_client:
        client = LastFmClient(api_key=settings.lastfm_api_key, http_client=http_client)
        yield MusicRecommendationService(client=client, daily_cache=_daily_cache)


@router.get(
    "/recommendations",
    response_model=MusicRecommendationResponse,
    response_model_exclude_none=True,
)
async def get_music_recommendation(
    artist: Annotated[str, Query(min_length=1, description="Seed band or artist name")],
    service: Annotated[MusicRecommendationService, Depends(get_music_service)],
    include_trace: Annotated[
        bool, Query(description="Include the 2-hop artist path in the response")
    ] = False,
) -> MusicRecommendationResponse:
    rec = await service.recommend(artist, include_trace=include_trace)
    return _to_response(rec)


@router.get(
    "/daily",
    response_model=MusicRecommendationResponse,
    response_model_exclude_none=True,
)
async def get_daily_music_recommendation(
    service: Annotated[MusicRecommendationService, Depends(get_music_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    include_trace: Annotated[
        bool, Query(description="Include the 2-hop artist path in the response")
    ] = False,
    refresh: Annotated[
        bool, Query(description="Bypass today's cache and roll a new recommendation")
    ] = False,
) -> MusicRecommendationResponse:
    rec = await service.recommend_daily(
        settings.lastfm_username,
        include_trace=include_trace,
        refresh=refresh,
    )
    return _to_response(rec)
