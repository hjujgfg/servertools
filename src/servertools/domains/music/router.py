from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Header, Query

from servertools.core.config import Settings, get_settings
from servertools.core.security import (
    extract_listenbrainz_token,
    is_valid_listenbrainz_token,
    verify_listenbrainz_token,
)
from servertools.domains.music.client import LastFmClient
from servertools.domains.music.repository import ScrobbleRecord, SqliteScrobbleRepository
from servertools.domains.music.schemas import (
    ListenBrainzSubmitRequest,
    ListenBrainzSubmitResponse,
    ListenBrainzValidateTokenResponse,
    MusicRecommendationResponse,
    ScrobbleCreateRequest,
    ScrobbleResponse,
    TrackRecommendation,
)
from servertools.domains.music.scrobble_service import ScrobbleInput, ScrobbleService
from servertools.domains.music.service import (
    DailyCache,
    MusicRecommendation,
    MusicRecommendationService,
)

router = APIRouter(prefix="/music", tags=["music"])
listenbrainz_router = APIRouter(prefix="/1", tags=["listenbrainz"])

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


def _to_scrobble_response(
    record: ScrobbleRecord, *, created: bool | None = None
) -> ScrobbleResponse:
    return ScrobbleResponse(
        id=record.id,
        artist=record.artist,
        track=record.track,
        album=record.album,
        played_at=record.played_at.isoformat(),
        created=created,
    )


async def get_music_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[MusicRecommendationService]:
    async with httpx.AsyncClient(timeout=10.0) as http_client:
        client = LastFmClient(api_key=settings.lastfm_api_key, http_client=http_client)
        yield MusicRecommendationService(client=client, daily_cache=_daily_cache)


def get_scrobble_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ScrobbleService:
    repo = SqliteScrobbleRepository(settings.db_path)
    return ScrobbleService(repository=repo)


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


@router.post(
    "/scrobbles",
    response_model=ScrobbleResponse,
    response_model_exclude_none=True,
)
def create_scrobble(
    body: ScrobbleCreateRequest,
    service: Annotated[ScrobbleService, Depends(get_scrobble_service)],
) -> ScrobbleResponse:
    record, created = service.record(
        artist=body.artist,
        track=body.track,
        played_at=body.timestamp,
        album=body.album,
    )
    return _to_scrobble_response(record, created=created)


@router.get(
    "/scrobbles",
    response_model=list[ScrobbleResponse],
    response_model_exclude_none=True,
)
def list_scrobbles(
    service: Annotated[ScrobbleService, Depends(get_scrobble_service)],
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
) -> list[ScrobbleResponse]:
    records = service.list_recent(limit=limit)
    return [_to_scrobble_response(rec) for rec in records]


@listenbrainz_router.get(
    "/validate-token",
    response_model=ListenBrainzValidateTokenResponse,
    response_model_exclude_none=True,
)
def validate_listenbrainz_token(
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: Annotated[str | None, Header()] = None,
    token: Annotated[str | None, Query()] = None,
) -> ListenBrainzValidateTokenResponse:
    provided = extract_listenbrainz_token(authorization=authorization, token_query=token)
    if is_valid_listenbrainz_token(provided, settings):
        return ListenBrainzValidateTokenResponse(
            message="Token valid.",
            valid=True,
            user_name=settings.lastfm_username or "servertools",
        )
    return ListenBrainzValidateTokenResponse(
        message="Token invalid.",
        valid=False,
    )


@listenbrainz_router.post(
    "/submit-listens",
    response_model=ListenBrainzSubmitResponse,
    dependencies=[Depends(verify_listenbrainz_token)],
)
def submit_listenbrainz_listens(
    body: ListenBrainzSubmitRequest,
    service: Annotated[ScrobbleService, Depends(get_scrobble_service)],
) -> ListenBrainzSubmitResponse:
    if body.listen_type == "playing_now":
        return ListenBrainzSubmitResponse(status="ok")

    items = [
        ScrobbleInput(
            artist=item.track_metadata.artist_name,
            track=item.track_metadata.track_name,
            album=item.track_metadata.release_name,
            played_at=(
                datetime.fromtimestamp(item.listened_at, tz=UTC)
                if item.listened_at is not None
                else None
            ),
        )
        for item in body.payload
    ]
    service.record_batch(items)
    return ListenBrainzSubmitResponse(status="ok")
