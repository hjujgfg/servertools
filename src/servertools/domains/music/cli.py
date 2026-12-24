import argparse
import asyncio
import json
import logging
from collections.abc import Sequence
from typing import Any

import httpx

from servertools.core.config import Settings, get_settings
from servertools.core.llm import DeepInfraClient
from servertools.domains.music.mb_client import ListenBrainzClient, MusicBrainzClient
from servertools.domains.music.mix_repository import SqliteMusicMixRepository
from servertools.domains.music.mix_service import DailyMixService
from servertools.domains.music.repository import (
    SqliteScrobbleRepository,
    SqliteTrackTagRepository,
)
from servertools.domains.music.verifier import ArtistVerificationService
from servertools.domains.music.yt_music import (
    YouTubePlaylistClient,
    YouTubeTrackResolver,
    build_queue_url,
)


def _configure_logging() -> None:
    app_logger = logging.getLogger("servertools")
    app_logger.setLevel(logging.INFO)
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: [%(name)s] %(message)s"))
        app_logger.addHandler(handler)


async def execute_daily_mix(
    settings: Settings,
    *,
    profile: str = "daily",
    seed_artist: str | None = None,
    tag: str | None = None,
    adventurousness: float | None = None,
    size: int | None = None,
    resolve_youtube: bool = True,
    sync_youtube: bool = False,
) -> dict[str, Any]:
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
        service = DailyMixService(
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

        # If sync is requested without OAuth configured, resolve queue URL gracefully instead
        oauth_ready = bool(
            settings.youtube_client_id
            and settings.youtube_client_secret
            and settings.youtube_refresh_token
        )
        effective_sync = sync_youtube and oauth_ready
        if sync_youtube and not oauth_ready:
            logging.getLogger("servertools.music.cli").warning(
                "Skipping YouTube playlist sync because YOUTUBE_CLIENT_ID / "
                "YOUTUBE_CLIENT_SECRET / YOUTUBE_REFRESH_TOKEN are not configured"
            )

        feedback = service.reconcile_feedback(profile_slug=profile)

        mix = await service.generate_mix(
            profile_slug=profile,
            seed_artist=seed_artist,
            tag=tag,
            adventurousness=adventurousness,
            size=size,
            resolve_youtube=resolve_youtube or effective_sync,
            sync_youtube=effective_sync,
        )

        video_ids = [i.youtube_video_id for i in mix.items if i.youtube_video_id]
        return {
            "mix_id": mix.id,
            "profile_slug": mix.profile_slug,
            "mix_date": mix.mix_date,
            "title": mix.title,
            "track_count": len(mix.items),
            "resolved_youtube_tracks": len(video_ids),
            "queue_url": build_queue_url(video_ids),
            "youtube_playlist_id": mix.youtube_playlist_id,
            "synced_at": mix.synced_at.isoformat() if mix.synced_at else None,
            "feedback_reconciled": {
                "mixes_scanned": feedback.mixes_scanned,
                "items_updated": feedback.items_updated,
                "played": feedback.played_count,
                "loved": feedback.loved_count,
                "skipped": feedback.skipped_count,
            },
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="servertools-music-daily-mix",
        description="Generate a Daily Mix and optionally resolve/sync to YouTube Music.",
    )
    parser.add_argument("--profile", default="daily", help="Mix profile slug (default: daily)")
    parser.add_argument("--seed-artist", default=None, help="Optional override seed artist")
    parser.add_argument("--tag", default=None, help="Optional override seed tag")
    parser.add_argument("--adventurousness", type=float, default=None, help="0.0 .. 1.0")
    parser.add_argument("--size", type=int, default=None, help="Track count (4..50)")
    parser.add_argument(
        "--no-resolve-youtube",
        action="store_true",
        help="Skip YouTube Art Track resolution",
    )
    parser.add_argument(
        "--sync-youtube",
        action="store_true",
        help="Sync generated mix to the profile's rolling YouTube Music playlist via OAuth",
    )
    return parser


def run_daily_mix(argv: Sequence[str] | None = None) -> None:
    _configure_logging()
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    summary = asyncio.run(
        execute_daily_mix(
            settings,
            profile=args.profile,
            seed_artist=args.seed_artist,
            tag=args.tag,
            adventurousness=args.adventurousness,
            size=args.size,
            resolve_youtube=not args.no_resolve_youtube,
            sync_youtube=args.sync_youtube,
        )
    )
    print(json.dumps(summary, ensure_ascii=False))
