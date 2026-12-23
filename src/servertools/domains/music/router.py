from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Header, Query

from servertools.core.config import Settings, get_settings
from servertools.core.exceptions import DomainError
from servertools.core.llm import DeepInfraClient
from servertools.core.security import (
    extract_listenbrainz_token,
    is_valid_listenbrainz_token,
    verify_listenbrainz_token,
    verify_webhook_api_key,
)
from servertools.domains.music.mb_client import ListenBrainzClient, MusicBrainzClient
from servertools.domains.music.mix_repository import (
    ArtistVerdictRecord,
    SqliteMusicMixRepository,
)
from servertools.domains.music.repository import (
    ScrobbleRecord,
    SqliteScrobbleRepository,
    SqliteTrackTagRepository,
    TrackTagRecord,
)
from servertools.domains.music.schemas import (
    ArtistVerdictOverrideRequest,
    ArtistVerdictResponse,
    ListenBrainzSubmitRequest,
    ListenBrainzSubmitResponse,
    ListenBrainzValidateTokenResponse,
    ScrobbleCreateRequest,
    ScrobbleResponse,
    TrackTagCreateRequest,
    TrackTagDeleteResponse,
    TrackTagResponse,
    VerdictLiteral,
    WebScrobblerSong,
    WebScrobblerWebhookRequest,
    WebScrobblerWebhookResponse,
)
from servertools.domains.music.scrobble_service import ScrobbleInput, ScrobbleService
from servertools.domains.music.tag_service import TrackTagService
from servertools.domains.music.verifier import ArtistVerificationService

router = APIRouter(prefix="/music", tags=["music"])
listenbrainz_router = APIRouter(prefix="/1", tags=["listenbrainz"])
webhook_router = APIRouter(prefix="/api/v1/music/webhooks", tags=["webhooks"])


def _to_verdict_response(
    record: ArtistVerdictRecord, *, cached: bool | None = None
) -> ArtistVerdictResponse:
    return ArtistVerdictResponse(
        artist=record.artist_name,
        artist_key=record.artist_key,
        mbid=record.mbid,
        verdict=record.verdict,
        confidence=record.confidence,
        source=record.source,
        signals=record.signals,
        reason=record.reason,
        cached=cached,
        updated_at=record.updated_at.isoformat(),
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


async def get_verifier_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[ArtistVerificationService]:
    repo = SqliteMusicMixRepository(settings.db_path)
    async with httpx.AsyncClient(timeout=15.0) as http_client:
        mb_client = MusicBrainzClient(
            http_client=http_client,
            user_agent=settings.musicbrainz_user_agent,
            cache=repo,
        )
        lb_client = ListenBrainzClient(
            http_client=http_client,
            user_agent=settings.musicbrainz_user_agent,
            base_url=settings.listenbrainz_base_url,
            labs_base_url=settings.listenbrainz_labs_base_url,
            token=settings.listenbrainz_token,
            similar_artists_algorithm=settings.listenbrainz_similar_artists_algorithm,
            similar_recordings_algorithm=settings.listenbrainz_similar_recordings_algorithm,
            cache=repo,
        )
        llm_client = (
            DeepInfraClient(
                api_key=settings.deepinfra_api_key,
                model=settings.deepinfra_model,
                http_client=http_client,
            )
            if settings.deepinfra_api_key
            else None
        )
        yield ArtistVerificationService(
            mb_client=mb_client,
            lb_client=lb_client,
            repository=repo,
            llm_client=llm_client,
        )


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
    "/verify",
    response_model=ArtistVerdictResponse,
    response_model_exclude_none=True,
)
async def verify_artist(
    artist: Annotated[str, Query(min_length=1, description="Artist name to verify")],
    service: Annotated[ArtistVerificationService, Depends(get_verifier_service)],
    mbid: Annotated[str | None, Query(description="Optional MusicBrainz artist MBID")] = None,
    refresh: Annotated[
        bool,
        Query(description="Bypass cached auto-verdicts and re-run provenance verification"),
    ] = False,
) -> ArtistVerdictResponse:
    result = await service.verify_artist(artist, mbid=mbid, refresh=refresh)
    return _to_verdict_response(result.verdict, cached=result.cached)


@router.post(
    "/verdicts",
    response_model=ArtistVerdictResponse,
    response_model_exclude_none=True,
)
async def set_artist_verdict(
    body: ArtistVerdictOverrideRequest,
    service: Annotated[ArtistVerificationService, Depends(get_verifier_service)],
) -> ArtistVerdictResponse:
    record = service.set_manual_verdict(
        artist_name=body.artist,
        verdict=body.verdict,
        reason=body.reason,
        mbid=body.mbid,
    )
    return _to_verdict_response(record)


@router.get(
    "/verdicts",
    response_model=list[ArtistVerdictResponse],
    response_model_exclude_none=True,
)
async def list_artist_verdicts(
    service: Annotated[ArtistVerificationService, Depends(get_verifier_service)],
    verdict: Annotated[VerdictLiteral | None, Query(description="Filter by verdict")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[ArtistVerdictResponse]:
    records = service.list_verdicts(verdict=verdict, limit=limit)
    return [_to_verdict_response(rec) for rec in records]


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
            user_name=settings.music_username or "servertools",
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
