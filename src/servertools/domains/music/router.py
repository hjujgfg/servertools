from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated

import httpx
from fastapi import APIRouter, Body, Depends, Header, Query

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
    DEFAULT_BUCKET_WEIGHTS,
    ArtistVerdictRecord,
    BridgeStatRecord,
    MixProfile,
    MixRecord,
    SqliteMusicMixRepository,
)
from servertools.domains.music.mix_service import DailyMixService
from servertools.domains.music.repository import (
    ScrobbleRecord,
    SqliteScrobbleRepository,
    SqliteTrackTagRepository,
    TrackTagRecord,
)
from servertools.domains.music.schemas import (
    ArtistVerdictOverrideRequest,
    ArtistVerdictResponse,
    BridgeStatResponse,
    FeedbackReconcileRequest,
    FeedbackReconcileResponse,
    ListenBrainzSubmitRequest,
    ListenBrainzSubmitResponse,
    ListenBrainzValidateTokenResponse,
    MixGenerateRequest,
    MixItemResponse,
    MixProfileResponse,
    MixProfileUpsertRequest,
    MixQueueUrlResponse,
    MixResponse,
    MixYouTubeSyncRequest,
    MixYouTubeSyncResponse,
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
from servertools.domains.music.yt_music import (
    YouTubePlaylistClient,
    YouTubeTrackResolver,
    build_queue_url,
)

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


def _to_profile_response(profile: MixProfile) -> MixProfileResponse:
    return MixProfileResponse(
        slug=profile.slug,
        name=profile.name,
        target_size=profile.target_size,
        adventurousness=profile.adventurousness,
        bucket_weights=dict(profile.bucket_weights),
        seed_source=profile.seed_source,
        seed_lookback_days=profile.seed_lookback_days,
        cooldown_days=profile.cooldown_days,
        context_prompt=profile.context_prompt,
        include_tags=list(profile.include_tags),
        exclude_tags=list(profile.exclude_tags),
        youtube_playlist_id=profile.youtube_playlist_id,
        updated_at=profile.updated_at.isoformat() if profile.updated_at else None,
    )


def _to_mix_response(mix: MixRecord) -> MixResponse:
    bucket_counts: dict[str, int] = {}
    items: list[MixItemResponse] = []
    video_ids: list[str] = []
    for item in mix.items:
        bucket_counts[item.bucket] = bucket_counts.get(item.bucket, 0) + 1
        if item.youtube_video_id:
            video_ids.append(item.youtube_video_id)
        items.append(
            MixItemResponse(
                position=item.position,
                artist=item.artist,
                track=item.track,
                bucket=item.bucket,
                artist_mbid=item.artist_mbid,
                recording_mbid=item.recording_mbid,
                youtube_video_id=item.youtube_video_id,
                bridge_strategy=item.bridge_strategy,
                bridge_genre=item.bridge_genre,
                reason=item.reason,
                trace=list(item.trace) if item.trace else None,
                outcome=item.outcome,
            )
        )
    return MixResponse(
        id=mix.id,
        profile_slug=mix.profile_slug,
        mix_date=mix.mix_date,
        title=mix.title,
        description=mix.description,
        seed=mix.seed,
        adventurousness=mix.adventurousness,
        youtube_playlist_id=mix.youtube_playlist_id,
        queue_url=build_queue_url(video_ids),
        synced_at=mix.synced_at.isoformat() if mix.synced_at else None,
        created_at=mix.created_at.isoformat(),
        bucket_counts=bucket_counts,
        items=items,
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


async def get_mix_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[DailyMixService]:
    mix_repo = SqliteMusicMixRepository(settings.db_path)
    scrobble_repo = SqliteScrobbleRepository(settings.db_path)
    tag_repo = SqliteTrackTagRepository(settings.db_path)
    async with httpx.AsyncClient(timeout=25.0) as http_client:
        mb_client = MusicBrainzClient(
            http_client=http_client,
            user_agent=settings.musicbrainz_user_agent,
            cache=mix_repo,
        )
        lb_client = ListenBrainzClient(
            http_client=http_client,
            user_agent=settings.musicbrainz_user_agent,
            base_url=settings.listenbrainz_base_url,
            labs_base_url=settings.listenbrainz_labs_base_url,
            token=settings.listenbrainz_token,
            similar_artists_algorithm=settings.listenbrainz_similar_artists_algorithm,
            similar_recordings_algorithm=settings.listenbrainz_similar_recordings_algorithm,
            cache=mix_repo,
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
        verifier = ArtistVerificationService(
            mb_client=mb_client,
            lb_client=lb_client,
            repository=mix_repo,
            llm_client=llm_client,
        )
        yt_resolver = YouTubeTrackResolver(
            cache=mix_repo,
            http_client=http_client,
            youtube_api_key=settings.youtube_api_key,
        )
        yt_playlist = YouTubePlaylistClient(
            client_id=settings.youtube_client_id,
            client_secret=settings.youtube_client_secret,
            refresh_token=settings.youtube_refresh_token,
            http_client=http_client,
        )
        yield DailyMixService(
            scrobble_repo=scrobble_repo,
            tag_repo=tag_repo,
            mix_repo=mix_repo,
            verdict_repo=mix_repo,
            mb_client=mb_client,
            lb_client=lb_client,
            verifier=verifier,
            llm_client=llm_client,
            yt_resolver=yt_resolver,
            yt_playlist_client=yt_playlist,
            default_mix_size=settings.music_default_mix_size,
            default_daily_playlist_id=settings.music_daily_mix_playlist_id,
            default_playlist_privacy=settings.music_youtube_playlist_privacy,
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


def _to_tag_response(record: TrackTagRecord, *, created: bool | None = None) -> TrackTagResponse:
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
    "/mixes/generate",
    response_model=MixResponse,
    response_model_exclude_none=True,
)
async def generate_mix(
    service: Annotated[DailyMixService, Depends(get_mix_service)],
    body: Annotated[MixGenerateRequest | None, Body()] = None,
    profile: Annotated[str | None, Query(description="Mix profile slug (default 'daily')")] = None,
    seed_artist: Annotated[str | None, Query(description="Override seed artist name")] = None,
    tag: Annotated[str | None, Query(description="Override seed genre/tag")] = None,
    adventurousness: Annotated[
        float | None, Query(ge=0.0, le=1.0, description="Override 0.0 (safe) .. 1.0 (wild)")
    ] = None,
    size: Annotated[int | None, Query(ge=4, le=50, description="Override track count")] = None,
    resolve_youtube: Annotated[
        bool | None, Query(description="Resolve tracks to YouTube Art Track IDs")
    ] = None,
    sync_youtube: Annotated[
        bool | None, Query(description="Sync mix to rolling YouTube Music playlist via OAuth")
    ] = None,
) -> MixResponse:
    effective_profile = profile or (body.profile if body else "daily")
    effective_seed_artist = (
        seed_artist if seed_artist is not None else (body.seed_artist if body else None)
    )
    effective_tag = tag if tag is not None else (body.tag if body else None)
    effective_adv = (
        adventurousness if adventurousness is not None else (body.adventurousness if body else None)
    )
    effective_size = size if size is not None else (body.size if body else None)
    effective_resolve = (
        resolve_youtube
        if resolve_youtube is not None
        else (body.resolve_youtube if body else False)
    )
    effective_sync = (
        sync_youtube if sync_youtube is not None else (body.sync_youtube if body else False)
    )

    mix = await service.generate_mix(
        profile_slug=effective_profile,
        seed_artist=effective_seed_artist,
        tag=effective_tag,
        adventurousness=effective_adv,
        size=effective_size,
        resolve_youtube=effective_resolve,
        sync_youtube=effective_sync,
    )
    return _to_mix_response(mix)


def _to_bridge_stat_response(stat: BridgeStatRecord) -> BridgeStatResponse:
    return BridgeStatResponse(
        bridge_strategy=stat.bridge_strategy,
        bridge_genre=stat.bridge_genre,
        shown_count=stat.shown_count,
        played_count=stat.played_count,
        loved_count=stat.loved_count,
        skipped_count=stat.skipped_count,
        updated_at=stat.updated_at.isoformat(),
    )


@router.post(
    "/mixes/reconcile-feedback",
    response_model=FeedbackReconcileResponse,
    response_model_exclude_none=True,
)
async def reconcile_mix_feedback(
    service: Annotated[DailyMixService, Depends(get_mix_service)],
    body: Annotated[FeedbackReconcileRequest | None, Body()] = None,
    lookback_days: Annotated[int | None, Query(ge=1, le=365)] = None,
    profile: Annotated[str | None, Query(description="Optional profile slug filter")] = None,
    match_window_days: Annotated[int | None, Query(ge=1, le=60)] = None,
) -> FeedbackReconcileResponse:
    effective_lookback = (
        lookback_days if lookback_days is not None else (body.lookback_days if body else 30)
    )
    effective_profile = profile if profile is not None else (body.profile if body else None)
    effective_window = (
        match_window_days
        if match_window_days is not None
        else (body.match_window_days if body else 7)
    )

    res = service.reconcile_feedback(
        lookback_days=effective_lookback,
        profile_slug=effective_profile,
        match_window_days=effective_window,
    )
    return FeedbackReconcileResponse(
        mixes_scanned=res.mixes_scanned,
        items_scanned=res.items_scanned,
        items_updated=res.items_updated,
        played_count=res.played_count,
        loved_count=res.loved_count,
        skipped_count=res.skipped_count,
        ai_slop_count=res.ai_slop_count,
        verdicts_flagged_ai_slop=res.verdicts_flagged_ai_slop,
        bridge_stats=[_to_bridge_stat_response(s) for s in res.bridge_stats],
    )


@router.get(
    "/bridge-stats",
    response_model=list[BridgeStatResponse],
    response_model_exclude_none=True,
)
async def list_bridge_stats(
    service: Annotated[DailyMixService, Depends(get_mix_service)],
) -> list[BridgeStatResponse]:
    return [_to_bridge_stat_response(s) for s in service.list_bridge_stats()]


@router.get(
    "/mixes/latest",
    response_model=MixResponse,
    response_model_exclude_none=True,
)
async def get_latest_mix(
    service: Annotated[DailyMixService, Depends(get_mix_service)],
    profile: Annotated[str, Query(description="Mix profile slug")] = "daily",
) -> MixResponse:
    mix = service.get_latest_mix(profile_slug=profile)
    return _to_mix_response(mix)


@router.get(
    "/mixes/{mix_id}",
    response_model=MixResponse,
    response_model_exclude_none=True,
)
async def get_mix_by_id(
    mix_id: int,
    service: Annotated[DailyMixService, Depends(get_mix_service)],
) -> MixResponse:
    mix = service.get_mix(mix_id)
    return _to_mix_response(mix)


@router.get(
    "/mixes/{mix_id}/queue-url",
    response_model=MixQueueUrlResponse,
    response_model_exclude_none=True,
)
async def get_mix_queue_url(
    mix_id: int,
    service: Annotated[DailyMixService, Depends(get_mix_service)],
    refresh: Annotated[
        bool, Query(description="Re-resolve YouTube Art Tracks bypassing cached IDs")
    ] = False,
) -> MixQueueUrlResponse:
    res = await service.get_mix_queue_url(mix_id, force_refresh=refresh)
    return MixQueueUrlResponse(
        mix_id=res.mix_id,
        queue_url=res.queue_url,
        video_ids=list(res.video_ids),
        resolved_count=res.resolved_count,
        total_count=res.total_count,
        unresolved_tracks=list(res.unresolved_tracks),
    )


@router.post(
    "/mixes/{mix_id}/sync-youtube",
    response_model=MixYouTubeSyncResponse,
    response_model_exclude_none=True,
)
async def sync_mix_to_youtube(
    mix_id: int,
    service: Annotated[DailyMixService, Depends(get_mix_service)],
    body: Annotated[MixYouTubeSyncRequest | None, Body()] = None,
    playlist_id: Annotated[str | None, Query(description="Override target YT playlist ID")] = None,
    privacy: Annotated[
        str | None, Query(description="Playlist privacy: private | unlisted | public")
    ] = None,
    refresh: Annotated[
        bool | None, Query(description="Re-resolve YouTube Art Tracks before syncing")
    ] = None,
) -> MixYouTubeSyncResponse:
    effective_playlist_id = (
        playlist_id if playlist_id is not None else (body.playlist_id if body else None)
    )
    effective_privacy = privacy if privacy is not None else (body.privacy if body else None)
    effective_refresh = (
        refresh if refresh is not None else (body.force_refresh if body else False)
    )

    res = await service.sync_mix_to_youtube(
        mix_id,
        playlist_id=effective_playlist_id,
        privacy=effective_privacy,
        force_refresh=effective_refresh,
    )
    return MixYouTubeSyncResponse(
        mix_id=res.mix_id,
        playlist_id=res.playlist_id,
        playlist_url=res.playlist_url,
        yt_music_url=res.yt_music_url,
        queue_url=res.queue_url,
        created_playlist=res.created_playlist,
        tracks_removed=res.tracks_removed,
        tracks_added=res.tracks_added,
        tracks_unresolved=res.tracks_unresolved,
        unresolved_tracks=list(res.unresolved_tracks),
        synced_at=res.synced_at.isoformat(),
    )


@router.get(
    "/profiles",
    response_model=list[MixProfileResponse],
    response_model_exclude_none=True,
)
async def list_mix_profiles(
    service: Annotated[DailyMixService, Depends(get_mix_service)],
) -> list[MixProfileResponse]:
    profiles = service.list_profiles()
    return [_to_profile_response(p) for p in profiles]


@router.put(
    "/profiles/{slug}",
    response_model=MixProfileResponse,
    response_model_exclude_none=True,
)
async def upsert_mix_profile(
    slug: str,
    body: MixProfileUpsertRequest,
    service: Annotated[DailyMixService, Depends(get_mix_service)],
) -> MixProfileResponse:
    weights = (
        {
            k: float(body.bucket_weights.get(k, DEFAULT_BUCKET_WEIGHTS[k]))
            for k in DEFAULT_BUCKET_WEIGHTS
        }
        if body.bucket_weights is not None
        else dict(DEFAULT_BUCKET_WEIGHTS)
    )
    saved = service.upsert_profile(
        MixProfile(
            slug=slug,
            name=body.name,
            target_size=body.target_size,
            adventurousness=body.adventurousness,
            bucket_weights=weights,
            seed_source=body.seed_source,
            seed_lookback_days=body.seed_lookback_days,
            cooldown_days=body.cooldown_days,
            context_prompt=body.context_prompt,
            include_tags=tuple(body.include_tags),
            exclude_tags=tuple(body.exclude_tags),
            youtube_playlist_id=body.youtube_playlist_id,
        )
    )
    return _to_profile_response(saved)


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
