import argparse
import asyncio
import json
import logging
from collections.abc import Sequence

import httpx

from servertools.core.config import Settings, get_settings
from servertools.core.llm import DeepInfraClient
from servertools.domains.videos.clients import (
    HnDiscoveryClient,
    LemmyDiscoveryClient,
    LobstersDiscoveryClient,
    YouTubeDataClient,
    YouTubeRssClient,
)
from servertools.domains.videos.repository import SqliteVideoRepository
from servertools.domains.videos.service import SyncOutcome, VideoDiscoveryService


def _configure_logging() -> None:
    app_logger = logging.getLogger("servertools")
    app_logger.setLevel(logging.INFO)
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: [%(name)s] %(message)s"))
        app_logger.addHandler(handler)


async def execute_sync(
    settings: Settings,
    *,
    max_quota_units: int | None = None,
    max_llm_judgements: int | None = None,
    max_search_probes: int | None = None,
    seed_defaults: bool = False,
) -> SyncOutcome:
    repo = SqliteVideoRepository(settings.db_path)
    if seed_defaults:
        repo.seed_default_sources()
    async with httpx.AsyncClient(timeout=20.0) as http_client:
        service = VideoDiscoveryService(
            repository=repo,
            youtube_client=YouTubeDataClient(
                api_key=settings.youtube_api_key, http_client=http_client
            ),
            llm_client=DeepInfraClient(
                api_key=settings.deepinfra_api_key,
                model=settings.deepinfra_model,
                http_client=http_client,
            ),
            rss_client=YouTubeRssClient(http_client=http_client),
            lemmy_client=LemmyDiscoveryClient(http_client=http_client),
            lobsters_client=LobstersDiscoveryClient(http_client=http_client),
            hn_client=HnDiscoveryClient(http_client=http_client),
            preferred_languages=settings.preferred_video_languages,
            min_duration_seconds=settings.videos_min_duration_seconds,
            daily_quota_budget=settings.videos_daily_quota_budget,
            daily_llm_limit=settings.videos_daily_llm_limit,
            max_search_probes_per_sync=settings.videos_max_search_probes_per_sync,
        )
        return await service.sync(
            max_quota_units=max_quota_units,
            max_llm_judgements=max_llm_judgements,
            max_search_probes=max_search_probes,
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="servertools-videos-sync",
        description="Run an anti-slop YouTube discovery and craft-scoring batch sync.",
    )
    parser.add_argument(
        "--max-quota",
        type=int,
        default=None,
        help="Optional per-run YouTube Data API quota cap",
    )
    parser.add_argument(
        "--max-llm",
        type=int,
        default=None,
        help="Optional per-run LLM craft-judgement cap",
    )
    parser.add_argument(
        "--max-search-probes",
        type=int,
        default=None,
        help="Optional per-run cap on rotating search.list probes (100 quota units each)",
    )
    parser.add_argument(
        "--seed-defaults",
        action="store_true",
        help="Idempotently add any new default discovery sources before syncing",
    )
    return parser


def run_sync(argv: Sequence[str] | None = None) -> None:
    _configure_logging()
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    outcome = asyncio.run(
        execute_sync(
            settings,
            max_quota_units=args.max_quota,
            max_llm_judgements=args.max_llm,
            max_search_probes=args.max_search_probes,
            seed_defaults=args.seed_defaults,
        )
    )
    summary = {
        "run_id": outcome.run_id,
        "sources_polled": outcome.sources_polled,
        "search_probes_run": outcome.search_probes_run,
        "hops_expanded": outcome.hops_expanded,
        "candidates_found": outcome.candidates_found,
        "new_candidates": outcome.new_candidates,
        "stage1_passed": outcome.stage1_passed,
        "videos_scored": outcome.videos_scored,
        "backlog_scored": outcome.backlog_scored,
        "videos_rejected": outcome.videos_rejected,
        "youtube_quota_used": outcome.youtube_quota_used,
        "source_errors": list(outcome.source_errors),
    }
    print(json.dumps(summary))
