import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from servertools.core.exceptions import DomainError, NotFoundError, UpstreamError
from servertools.core.llm import LLMClient
from servertools.domains.videos.clients import (
    DiscoveredCandidate,
    HnDiscoveryProtocol,
    RedditDiscoveryProtocol,
    YouTubeClient,
    YouTubeRssDiscoveryClient,
    extract_video_id,
)
from servertools.domains.videos.repository import (
    DiscoverySourceRecord,
    FeedQuery,
    VideoChannelRecord,
    VideoFeedbackRecord,
    VideoRecord,
    VideoRepository,
    VideoStatsSnapshot,
    VideoWithContext,
)
from servertools.domains.videos.scoring import (
    Stage1Candidate,
    check_hard_prefilters,
    compute_stage1_metrics,
    judge_video_craft,
    select_stage1_survivors,
)

logger = logging.getLogger("servertools.videos")

_SLOP_REJECT_SCORE_FLOOR = 4.0
_SLOP_FLAGGED_REJECT_SCORE_FLOOR = 5.0
_YT_BATCH_SIZE = 50


@dataclass(frozen=True)
class FeedbackOutcome:
    record: VideoFeedbackRecord
    channel_trust_state: str
    channel_auto_blocked: bool = False


@dataclass(frozen=True)
class SyncOutcome:
    run_id: int
    started_at: datetime
    finished_at: datetime
    sources_polled: int
    source_errors: tuple[str, ...]
    candidates_found: int
    new_candidates: int
    stage1_passed: int
    videos_scored: int
    videos_rejected: int
    youtube_quota_used: int
    error: str | None = None


class VideoDiscoveryService:
    """HTTP-agnostic business logic for anti-slop YouTube video discovery and scoring."""

    def __init__(
        self,
        *,
        repository: VideoRepository,
        youtube_client: YouTubeClient,
        llm_client: LLMClient,
        rss_client: YouTubeRssDiscoveryClient | None = None,
        reddit_client: RedditDiscoveryProtocol | None = None,
        hn_client: HnDiscoveryProtocol | None = None,
        preferred_languages: Sequence[str] = ("en", "ru"),
        min_duration_seconds: int = 600,
        daily_quota_budget: int = 2500,
        daily_llm_limit: int = 25,
        slop_auto_block_threshold: int = 2,
        love_auto_trust_threshold: int = 2,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._repo = repository
        self._youtube = youtube_client
        self._llm = llm_client
        self._rss = rss_client
        self._reddit = reddit_client
        self._hn = hn_client
        self._preferred_languages = tuple(
            lang.strip().lower() for lang in preferred_languages if lang.strip()
        )
        self._min_duration_seconds = max(0, min_duration_seconds)
        self._daily_quota_budget = max(0, daily_quota_budget)
        self._daily_llm_limit = max(0, daily_llm_limit)
        self._slop_auto_block_threshold = max(1, slop_auto_block_threshold)
        self._love_auto_trust_threshold = max(1, love_auto_trust_threshold)
        self._clock = clock or (lambda: datetime.now(UTC))

    async def inspect_video(
        self,
        url_or_id: str,
        *,
        force_rescore: bool = False,
        discovered_via: str = "manual",
    ) -> VideoWithContext:
        video_id = extract_video_id(url_or_id)

        existing = self._repo.get_video(video_id)
        if existing is not None and not force_rescore and existing.video.craft_score is not None:
            return existing

        videos = await self._youtube.get_videos([video_id])
        if not videos:
            raise NotFoundError(f"YouTube video '{video_id}' not found")
        yt_video = videos[0]

        channels = await self._youtube.get_channels([yt_video.channel_id])
        yt_channel = channels[0] if channels else None
        comments = await self._youtube.get_top_comments(video_id, max_results=20)

        now = self._clock()
        channel_record = self._repo.upsert_channel(
            VideoChannelRecord(
                channel_id=yt_video.channel_id,
                name=yt_channel.name if yt_channel else yt_video.channel_title,
                subscriber_count=yt_channel.subscriber_count if yt_channel else None,
                video_count=yt_channel.video_count if yt_channel else None,
                published_at=yt_channel.published_at if yt_channel else None,
                uploads_playlist_id=yt_channel.uploads_playlist_id if yt_channel else None,
                last_fetched_at=now,
            )
        )

        metrics = compute_stage1_metrics(
            yt_video,
            yt_channel,
            now=now,
            preferred_languages=self._preferred_languages,
        )
        judgement = await judge_video_craft(
            self._llm,
            yt_video,
            yt_channel,
            metrics,
            comments,
        )

        is_rejected = judgement.craft_score < _SLOP_REJECT_SCORE_FLOOR or (
            bool(judgement.slop_flags) and judgement.craft_score < _SLOP_FLAGGED_REJECT_SCORE_FLOOR
        )
        status = "rejected" if is_rejected else "scored"

        discovered_at = existing.video.discovered_at if existing is not None else now
        source_label = existing.video.discovered_via if existing is not None else discovered_via

        self._repo.upsert_video(
            VideoRecord(
                video_id=yt_video.video_id,
                channel_id=channel_record.channel_id,
                title=yt_video.title,
                url=yt_video.url,
                thumbnail_url=yt_video.thumbnail_url,
                published_at=yt_video.published_at,
                duration_seconds=yt_video.duration_seconds,
                length_bucket=metrics.length_bucket,
                language=judgement.language or metrics.language,
                views=yt_video.views,
                likes=yt_video.likes,
                comments=yt_video.comments,
                breakout_ratio=metrics.breakout_ratio,
                like_ratio=metrics.like_ratio,
                comment_ratio=metrics.comment_ratio,
                pre_score=metrics.pre_score,
                craft_score=judgement.craft_score,
                experience_mode=judgement.experience_mode,
                topics=judgement.topics,
                slop_flags=judgement.slop_flags,
                pitch=judgement.pitch,
                why_notable=judgement.why_notable,
                discovered_via=source_label,
                status=status,
                discovered_at=discovered_at,
                scored_at=now,
            )
        )
        self._repo.recompute_channel_avg_craft_score(channel_record.channel_id)

        stored = self._repo.get_video(video_id)
        if stored is None:
            raise NotFoundError(f"YouTube video '{video_id}' could not be loaded after saving")
        return stored

    def get_feed(self, query: FeedQuery) -> tuple[list[VideoWithContext], int]:
        return self._repo.list_feed(query)

    def record_feedback(
        self,
        *,
        video_id: str,
        state: str,
        note: str | None = None,
    ) -> FeedbackOutcome:
        clean_id = video_id.strip()
        existing = self._repo.get_video(clean_id)
        if existing is None:
            raise NotFoundError(f"Video '{clean_id}' not found")

        clean_note = note.strip() or None if note is not None else None
        fb_record = self._repo.set_feedback(
            video_id=clean_id,
            state=state,
            note=clean_note,
            updated_at=self._clock(),
        )

        channel_id = existing.channel.channel_id
        trust_state = existing.channel.trust_state
        auto_blocked = False

        if state == "slop" and trust_state not in {"seed", "blocked"}:
            slop_count = self._repo.count_channel_feedback(channel_id, "slop")
            if slop_count >= self._slop_auto_block_threshold:
                self._repo.update_channel_trust_state(channel_id, "blocked")
                trust_state = "blocked"
                auto_blocked = True
        elif state == "loved" and trust_state == "discovered":
            loved_count = self._repo.count_channel_feedback(channel_id, "loved")
            if loved_count >= self._love_auto_trust_threshold:
                self._repo.update_channel_trust_state(channel_id, "trusted")
                trust_state = "trusted"

        return FeedbackOutcome(
            record=fb_record,
            channel_trust_state=trust_state,
            channel_auto_blocked=auto_blocked,
        )

    def list_sources(
        self, *, enabled_only: bool = False, seed_defaults_if_empty: bool = False
    ) -> list[DiscoverySourceRecord]:
        sources = self._repo.list_sources(enabled_only=enabled_only)
        if not sources and seed_defaults_if_empty and not self._repo.list_sources():
            self._repo.seed_default_sources()
            sources = self._repo.list_sources(enabled_only=enabled_only)
        return sources

    def add_source(
        self, *, kind: str, value: str, enabled: bool = True
    ) -> tuple[DiscoverySourceRecord, bool]:
        clean_value = _normalize_source_value(kind, value)
        return self._repo.add_source(kind=kind, value=clean_value, enabled=enabled)

    def delete_source(self, source_id: int) -> bool:
        return self._repo.delete_source(source_id)

    def get_stats(self) -> VideoStatsSnapshot:
        today_start = _utc_day_start(self._clock())
        return self._repo.get_stats(today_start=today_start)

    async def sync(
        self,
        *,
        max_quota_units: int | None = None,
        max_llm_judgements: int | None = None,
        seed_defaults_if_empty: bool = True,
    ) -> SyncOutcome:
        started_at = self._clock()
        today_start = _utc_day_start(started_at)

        quota_used_today = self._repo.get_quota_used_since(today_start)
        llm_used_today = self._repo.get_videos_scored_since(today_start)

        quota_budget = max(0, self._daily_quota_budget - quota_used_today)
        if max_quota_units is not None:
            quota_budget = min(quota_budget, max(0, max_quota_units))

        llm_budget = max(0, self._daily_llm_limit - llm_used_today)
        if max_llm_judgements is not None:
            llm_budget = min(llm_budget, max(0, max_llm_judgements))

        run_id = self._repo.start_discovery_run(started_at)
        source_errors: list[str] = []
        sources_polled = 0
        candidates_found = 0
        new_candidates_count = 0
        stage1_passed_count = 0
        videos_scored = 0
        videos_rejected = 0
        quota_used = 0

        try:
            if seed_defaults_if_empty and not self._repo.list_sources():
                self._repo.seed_default_sources()

            sources = self._repo.list_sources(enabled_only=True)
            seed_channel_ids = {s.value for s in sources if s.kind == "seed_channel"}

            # 1. Poll zero-quota discovery sources (Reddit, HN, Seed RSS)
            discovered_by_id: dict[str, DiscoveredCandidate] = {}
            for src in sources:
                polled_candidates, err = await self._poll_source(src)
                if err is not None:
                    source_errors.append(err)
                    continue
                sources_polled += 1
                self._repo.mark_source_polled(src.id, self._clock())
                for cand in polled_candidates:
                    if cand.video_id not in discovered_by_id:
                        discovered_by_id[cand.video_id] = cand

            candidates_found = len(discovered_by_id)
            if not discovered_by_id or quota_budget == 0:
                finished_at = self._clock()
                error_summary = "; ".join(source_errors) if source_errors else None
                self._repo.finish_discovery_run(
                    run_id,
                    finished_at=finished_at,
                    candidates_found=candidates_found,
                    videos_scored=0,
                    youtube_quota_used=0,
                    error=error_summary,
                )
                return SyncOutcome(
                    run_id=run_id,
                    started_at=started_at,
                    finished_at=finished_at,
                    sources_polled=sources_polled,
                    source_errors=tuple(source_errors),
                    candidates_found=candidates_found,
                    new_candidates=0,
                    stage1_passed=0,
                    videos_scored=0,
                    videos_rejected=0,
                    youtube_quota_used=0,
                    error=error_summary,
                )

            # 2. Skip already-known video IDs before touching YouTube Data API quota
            existing_ids = self._repo.get_existing_video_ids(list(discovered_by_id.keys()))
            new_candidates = [
                cand for vid, cand in discovered_by_id.items() if vid not in existing_ids
            ]
            new_candidates_count = len(new_candidates)

            if not new_candidates:
                finished_at = self._clock()
                error_summary = "; ".join(source_errors) if source_errors else None
                self._repo.finish_discovery_run(
                    run_id,
                    finished_at=finished_at,
                    candidates_found=candidates_found,
                    videos_scored=0,
                    youtube_quota_used=0,
                    error=error_summary,
                )
                return SyncOutcome(
                    run_id=run_id,
                    started_at=started_at,
                    finished_at=finished_at,
                    sources_polled=sources_polled,
                    source_errors=tuple(source_errors),
                    candidates_found=candidates_found,
                    new_candidates=0,
                    stage1_passed=0,
                    videos_scored=0,
                    videos_rejected=0,
                    youtube_quota_used=0,
                    error=error_summary,
                )

            # 3. Stage 1: Batch-fetch YouTube video & channel metadata within quota
            yt_videos = []
            new_ids = [c.video_id for c in new_candidates]
            for idx in range(0, len(new_ids), _YT_BATCH_SIZE):
                if quota_used >= quota_budget:
                    break
                batch = new_ids[idx : idx + _YT_BATCH_SIZE]
                yt_videos.extend(await self._youtube.get_videos(batch))
                quota_used += 1

            channel_ids = list({v.channel_id for v in yt_videos})
            yt_channels_by_id = {}
            for idx in range(0, len(channel_ids), _YT_BATCH_SIZE):
                if quota_used >= quota_budget:
                    break
                batch = channel_ids[idx : idx + _YT_BATCH_SIZE]
                fetched_channels = await self._youtube.get_channels(batch)
                quota_used += 1
                for ch in fetched_channels:
                    yt_channels_by_id[ch.channel_id] = ch

            now = self._clock()
            stage1_passing: list[Stage1Candidate] = []
            for yt_video in yt_videos:
                yt_channel = yt_channels_by_id.get(yt_video.channel_id)
                is_seed = yt_video.channel_id in seed_channel_ids
                stored_channel = self._repo.upsert_channel(
                    VideoChannelRecord(
                        channel_id=yt_video.channel_id,
                        name=yt_channel.name if yt_channel else yt_video.channel_title,
                        subscriber_count=yt_channel.subscriber_count if yt_channel else None,
                        video_count=yt_channel.video_count if yt_channel else None,
                        published_at=yt_channel.published_at if yt_channel else None,
                        uploads_playlist_id=yt_channel.uploads_playlist_id if yt_channel else None,
                        trust_state="seed" if is_seed else "discovered",
                        last_fetched_at=now,
                    )
                )
                if is_seed and stored_channel.trust_state == "discovered":
                    self._repo.update_channel_trust_state(stored_channel.channel_id, "seed")
                    stored_channel = self._repo.get_channel(stored_channel.channel_id) or (
                        stored_channel
                    )

                metrics = compute_stage1_metrics(
                    yt_video,
                    yt_channel,
                    now=now,
                    preferred_languages=self._preferred_languages,
                )
                rejection_reasons = check_hard_prefilters(
                    yt_video,
                    channel_trust_state=stored_channel.trust_state,
                    min_duration_seconds=self._min_duration_seconds,
                )
                discovered_via = discovered_by_id[yt_video.video_id].discovered_via
                status = "rejected" if rejection_reasons else "candidate"
                if rejection_reasons:
                    videos_rejected += 1
                else:
                    stage1_passing.append(
                        Stage1Candidate(
                            video=yt_video,
                            channel=yt_channel,
                            metrics=metrics,
                            channel_trust_state=stored_channel.trust_state,
                        )
                    )

                self._repo.upsert_video(
                    VideoRecord(
                        video_id=yt_video.video_id,
                        channel_id=stored_channel.channel_id,
                        title=yt_video.title,
                        url=yt_video.url,
                        thumbnail_url=yt_video.thumbnail_url,
                        published_at=yt_video.published_at,
                        duration_seconds=yt_video.duration_seconds,
                        length_bucket=metrics.length_bucket,
                        language=metrics.language,
                        views=yt_video.views,
                        likes=yt_video.likes,
                        comments=yt_video.comments,
                        breakout_ratio=metrics.breakout_ratio,
                        like_ratio=metrics.like_ratio,
                        comment_ratio=metrics.comment_ratio,
                        pre_score=metrics.pre_score,
                        craft_score=None,
                        experience_mode=None,
                        topics=(),
                        slop_flags=(),
                        pitch=None,
                        why_notable=None,
                        discovered_via=discovered_via,
                        status=status,
                        discovered_at=now,
                        scored_at=None,
                    )
                )

            stage1_passed_count = len(stage1_passing)

            # 4. Stage 2: Select top survivors and judge craft with Gemma-4
            remaining_quota_for_comments = max(0, quota_budget - quota_used)
            survivor_limit = min(llm_budget, remaining_quota_for_comments)
            survivors = select_stage1_survivors(stage1_passing, limit=survivor_limit)

            for survivor in survivors:
                if quota_used >= quota_budget or videos_scored >= llm_budget:
                    break
                yt_video = survivor.video
                yt_channel = survivor.channel
                metrics = survivor.metrics
                discovered_via = discovered_by_id[yt_video.video_id].discovered_via
                try:
                    comments = await self._youtube.get_top_comments(
                        yt_video.video_id, max_results=20
                    )
                    quota_used += 1
                    judgement = await judge_video_craft(
                        self._llm,
                        yt_video,
                        yt_channel,
                        metrics,
                        comments,
                    )
                except UpstreamError as exc:
                    logger.warning(
                        "Stage-2 scoring failed for %s: %s", yt_video.video_id, exc.message
                    )
                    source_errors.append(f"score:{yt_video.video_id}: {exc.message}")
                    continue

                scored_now = self._clock()
                is_slop_rejected = judgement.craft_score < _SLOP_REJECT_SCORE_FLOOR or (
                    bool(judgement.slop_flags)
                    and judgement.craft_score < _SLOP_FLAGGED_REJECT_SCORE_FLOOR
                )
                final_status = "rejected" if is_slop_rejected else "scored"
                if is_slop_rejected:
                    videos_rejected += 1
                videos_scored += 1

                self._repo.upsert_video(
                    VideoRecord(
                        video_id=yt_video.video_id,
                        channel_id=yt_video.channel_id,
                        title=yt_video.title,
                        url=yt_video.url,
                        thumbnail_url=yt_video.thumbnail_url,
                        published_at=yt_video.published_at,
                        duration_seconds=yt_video.duration_seconds,
                        length_bucket=metrics.length_bucket,
                        language=judgement.language or metrics.language,
                        views=yt_video.views,
                        likes=yt_video.likes,
                        comments=yt_video.comments,
                        breakout_ratio=metrics.breakout_ratio,
                        like_ratio=metrics.like_ratio,
                        comment_ratio=metrics.comment_ratio,
                        pre_score=metrics.pre_score,
                        craft_score=judgement.craft_score,
                        experience_mode=judgement.experience_mode,
                        topics=judgement.topics,
                        slop_flags=judgement.slop_flags,
                        pitch=judgement.pitch,
                        why_notable=judgement.why_notable,
                        discovered_via=discovered_via,
                        status=final_status,
                        discovered_at=now,
                        scored_at=scored_now,
                    )
                )
                self._repo.recompute_channel_avg_craft_score(yt_video.channel_id)

            finished_at = self._clock()
            error_summary = "; ".join(source_errors) if source_errors else None
            self._repo.finish_discovery_run(
                run_id,
                finished_at=finished_at,
                candidates_found=candidates_found,
                videos_scored=videos_scored,
                youtube_quota_used=quota_used,
                error=error_summary,
            )
            return SyncOutcome(
                run_id=run_id,
                started_at=started_at,
                finished_at=finished_at,
                sources_polled=sources_polled,
                source_errors=tuple(source_errors),
                candidates_found=candidates_found,
                new_candidates=new_candidates_count,
                stage1_passed=stage1_passed_count,
                videos_scored=videos_scored,
                videos_rejected=videos_rejected,
                youtube_quota_used=quota_used,
                error=error_summary,
            )
        except Exception as exc:
            self._repo.finish_discovery_run(
                run_id,
                finished_at=self._clock(),
                candidates_found=candidates_found,
                videos_scored=videos_scored,
                youtube_quota_used=quota_used,
                error=str(exc),
            )
            raise

    async def _poll_source(
        self, source: DiscoverySourceRecord
    ) -> tuple[list[DiscoveredCandidate], str | None]:
        try:
            if source.kind == "subreddit":
                if self._reddit is None:
                    return [], None
                return await self._reddit.fetch_subreddit_videos(source.value), None
            if source.kind == "seed_channel":
                if self._rss is None:
                    return [], None
                return await self._rss.fetch_channel_videos(source.value), None
            if source.kind == "hn":
                if self._hn is None:
                    return [], None
                try:
                    min_points = int(source.value)
                except ValueError:
                    min_points = 30
                return await self._hn.fetch_videos(min_points=min_points), None
            return [], None
        except UpstreamError as exc:
            logger.warning(
                "Discovery source %s:%s failed: %s", source.kind, source.value, exc.message
            )
            return [], f"{source.kind}:{source.value}: {exc.message}"


def _utc_day_start(dt: datetime) -> datetime:
    utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return utc_dt.replace(hour=0, minute=0, second=0, microsecond=0)


def _normalize_source_value(kind: str, value: str) -> str:
    clean = value.strip()
    if not clean:
        raise DomainError("Discovery source value cannot be empty")
    if kind == "subreddit":
        if clean.lower().startswith("/r/"):
            clean = clean[3:]
        elif clean.lower().startswith("r/"):
            clean = clean[2:]
        clean = clean.strip("/")
        if not clean:
            raise DomainError("Subreddit name cannot be empty")
        return clean
    if kind == "hn":
        try:
            points = int(clean)
        except ValueError as exc:
            raise DomainError(
                "HN source value must be a minimum points integer (e.g. '30')"
            ) from exc
        if points < 0:
            raise DomainError("HN minimum points must be non-negative")
        return str(points)
    return clean
