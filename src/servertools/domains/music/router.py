from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Header, Query

from servertools.core.config import Settings, get_settings
from servertools.core.exceptions import DomainError
from servertools.core.security import (
    extract_listenbrainz_token,
    is_valid_listenbrainz_token,
    verify_listenbrainz_token,
    verify_webhook_api_key,
)
from servertools.domains.music.client import LastFmClient
from servertools.domains.music.repository import (
    ScrobbleRecord,
    SqliteScrobbleRepository,
    SqliteTrackTagRepository,
    TrackTagRecord,
)
from servertools.domains.music.schemas import (
    LastFmRecentTrackResponse,
    ListenBrainzSubmitRequest,
    ListenBrainzSubmitResponse,
    ListenBrainzValidateTokenResponse,
    MusicRecommendationResponse,
    ScrobbleCreateRequest,
    ScrobbleResponse,
    TrackRecommendation,
    TrackTagCreateRequest,
    TrackTagDeleteResponse,
    TrackTagResponse,
    WebScrobblerSong,
    WebScrobblerWebhookRequest,
    WebScrobblerWebhookResponse,
)
from servertools.domains.music.scrobble_service import ScrobbleInput, ScrobbleService
from servertools.domains.music.service import (
    DailyCache,
    MusicRecommendation,
    MusicRecommendationService,
)
from servertools.domains.music.tag_service import TrackTagService

router = APIRouter(prefix="/music", tags=["music"])
listenbrainz_router = APIRouter(prefix="/1", tags=["listenbrainz"])
webhook_router = APIRouter(prefix="/api/v1/music/webhooks", tags=["webhooks"])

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


def get_track_tag_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> TrackTagService:
    repo = SqliteTrackTagRepository(settings.db_path)
    return TrackTagService(repository=repo)


def _to_tag_response(
    record: TrackTagRecord, *, created: bool | None = None
) -> TrackTagResponse:
    return TrackTagResponse(
        artist=record.artist,
        track=record.track,
        tag=record.tag,
        created_at=record.created_at.isoformat(),
        created=created,
    )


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


@router.get(
    "/lastfm/users/{username}/recent",
    response_model=list[LastFmRecentTrackResponse],
    response_model_exclude_none=True,
)
async def get_lastfm_user_recent_tracks(
    username: str,
    service: Annotated[MusicRecommendationService, Depends(get_music_service)],
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
) -> list[LastFmRecentTrackResponse]:
    tracks = await service.get_user_recent_tracks(username, limit=limit)
    return [
        LastFmRecentTrackResponse(
            artist=t.artist,
            track=t.track,
            album=t.album,
            url=t.url,
            played_at=t.played_at.isoformat() if t.played_at else None,
            now_playing=t.now_playing,
        )
        for t in tracks
    ]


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


@router.post(
    "/tracks/tags",
    response_model=TrackTagResponse,
    response_model_exclude_none=True,
)
def add_track_tag(
    body: TrackTagCreateRequest,
    service: Annotated[TrackTagService, Depends(get_track_tag_service)],
) -> TrackTagResponse:
    record, created = service.add_tag(artist=body.artist, track=body.track, tag=body.tag)
    return _to_tag_response(record, created=created)


@router.delete(
    "/tracks/tags",
    response_model=TrackTagDeleteResponse,
)
def delete_track_tag(
    artist: Annotated[str, Query(min_length=1)],
    track: Annotated[str, Query(min_length=1)],
    tag: Annotated[str, Query(min_length=1)],
    service: Annotated[TrackTagService, Depends(get_track_tag_service)],
) -> TrackTagDeleteResponse:
    deleted = service.remove_tag(artist=artist, track=track, tag=tag)
    return TrackTagDeleteResponse(deleted=deleted)


@router.get(
    "/tracks/tags",
    response_model=list[TrackTagResponse],
    response_model_exclude_none=True,
)
def list_track_tags(
    service: Annotated[TrackTagService, Depends(get_track_tag_service)],
    tag: Annotated[str | None, Query(description="List tracks with this tag")] = None,
    artist: Annotated[str | None, Query(description="Artist name (use with track)")] = None,
    track: Annotated[str | None, Query(description="Track name (use with artist)")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[TrackTagResponse]:
    if tag is not None:
        records = service.list_tracks_by_tag(tag=tag, limit=limit)
    elif artist is not None and track is not None:
        records = service.list_tags_for_track(artist=artist, track=track)
    else:
        raise DomainError("Provide either 'tag' or both 'artist' and 'track'")
    return [_to_tag_response(rec) for rec in records]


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


def _extract_web_scrobbler_song(
    song: WebScrobblerSong, event_time_ms: int | float | None
) -> tuple[str | None, str | None, str | None, datetime | None]:
    proc = song.processed
    parsed = song.parsed
    artist = (proc.artist if proc and proc.artist else None) or (parsed.artist if parsed else None)
    track = (proc.track if proc and proc.track else None) or (parsed.track if parsed else None)
    album = (proc.album if proc and proc.album else None) or (parsed.album if parsed else None)

    played_at: datetime | None = None
    if song.metadata and song.metadata.startTimestamp is not None:
        played_at = datetime.fromtimestamp(song.metadata.startTimestamp, tz=UTC)
    elif event_time_ms is not None:
        played_at = datetime.fromtimestamp(event_time_ms / 1000.0, tz=UTC)

    return artist, track, album, played_at


@webhook_router.post(
    "/web-scrobbler",
    response_model=WebScrobblerWebhookResponse,
    dependencies=[Depends(verify_webhook_api_key)],
)
def handle_web_scrobbler_webhook(
    body: WebScrobblerWebhookRequest,
    scrobble_service: Annotated[ScrobbleService, Depends(get_scrobble_service)],
    tag_service: Annotated[TrackTagService, Depends(get_track_tag_service)],
) -> WebScrobblerWebhookResponse:
    event = body.eventName.strip().lower()

    if event in {"loved", "unloved"}:
        if body.data.song is None:
            return WebScrobblerWebhookResponse(status="ignored", event=event)
        artist, track, _, _ = _extract_web_scrobbler_song(body.data.song, body.time)
        if not artist or not track:
            return WebScrobblerWebhookResponse(status="ignored", event=event)
        is_loved = body.data.isLoved if body.data.isLoved is not None else (event == "loved")
        tag_service.set_loved(artist=artist, track=track, is_loved=is_loved)
        return WebScrobblerWebhookResponse(status="ok", event=event, processed=1)

    if event == "scrobble":
        songs = body.data.songs or ([body.data.song] if body.data.song is not None else [])
        count = 0
        for song in songs:
            artist, track, album, played_at = _extract_web_scrobbler_song(song, body.time)
            if artist and track:
                scrobble_service.record(
                    artist=artist,
                    track=track,
                    album=album,
                    played_at=played_at,
                )
                count += 1
        return WebScrobblerWebhookResponse(status="ok", event=event, processed=count)

    return WebScrobblerWebhookResponse(status="ignored", event=event)
