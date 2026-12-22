import logging
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from servertools.core.exceptions import DomainError, NotFoundError, UpstreamError
from servertools.core.llm import LLMClient
from servertools.domains.videos.clients import (
    DiscoveredCandidate,
    HnDiscoveryProtocol,
    LemmyDiscoveryProtocol,
    LobstersDiscoveryProtocol,
    YouTubeChannelMeta,
    YouTubeClient,
    YouTubeRssDiscoveryClient,
    YouTubeVideoMeta,
    extract_video_id,
    extract_youtube_channel_refs_from_text,
    extract_youtube_video_ids_from_text,
    parse_lemmy_community_ref,
)
from servertools.domains.videos.repository import (
    DiscoveryHopRecord,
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
    CraftJudgement,
    Stage1Candidate,
    Stage1Metrics,
    check_hard_prefilters,
    compute_stage1_metrics,
    judge_video_craft,
    select_stage1_survivors,
)

logger = logging.getLogger("servertools.videos")

_SLOP_REJECT_SCORE_FLOOR = 4.0
_SLOP_FLAGGED_REJECT_SCORE_FLOOR = 5.0
_HOP_MIN_CRAFT_SCORE = 7.5
_DEFAULT_PICK_MIN_CRAFT_SCORE = 6.5
_YT_BATCH_SIZE = 50
_SEARCH_PROBE_QUOTA_COST = 100
_SEARCH_RESERVE_QUOTA_UNITS = 50
_SEARCH_LOOKBACK_DAYS = 90
_MAX_HOPS_PER_SYNC = 25
_MAX_FEATURED_CHANNELS_PER_HOP = 10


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
    search_probes_run: int = 0
    hops_expanded: int = 0
    backlog_scored: int = 0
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
        lemmy_client: LemmyDiscoveryProtocol | None = None,
        lobsters_client: LobstersDiscoveryProtocol | None = None,
        hn_client: HnDiscoveryProtocol | None = None,
        preferred_languages: Sequence[str] = ("en", "ru"),
        min_duration_seconds: int = 600,
        daily_quota_budget: int = 2500,
        daily_llm_limit: int = 25,
        max_search_probes_per_sync: int = 10,
        pick_cooldown_days: int = 7,
        slop_auto_block_threshold: int = 2,
        love_auto_trust_threshold: int = 2,
        clock: Callable[[], datetime] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._repo = repository
        self._youtube = youtube_client
        self._llm = llm_client
        self._rss = rss_client
        self._lemmy = lemmy_client
        self._lobsters = lobsters_client
        self._hn = hn_client
        self._preferred_languages = tuple(
            lang.strip().lower() for lang in preferred_languages if lang.strip()
        )
        self._min_duration_seconds = max(0, min_duration_seconds)
        self._daily_quota_budget = max(0, daily_quota_budget)
        self._daily_llm_limit = max(0, daily_llm_limit)
        self._max_search_probes_per_sync = max(0, max_search_probes_per_sync)
        self._pick_cooldown_days = max(0, pick_cooldown_days)
        self._slop_auto_block_threshold = max(1, slop_auto_block_threshold)
        self._love_auto_trust_threshold = max(1, love_auto_trust_threshold)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._rng = rng or random.Random()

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
        self._enqueue_hops_from_video(yt_video, judgement, now=now)

        stored = self._repo.get_video(video_id)
        if stored is None:
            raise NotFoundError(f"YouTube video '{video_id}' could not be loaded after saving")
        return stored

    def get_feed(self, query: FeedQuery) -> tuple[list[VideoWithContext], int]:
        return self._repo.list_feed(query)

    def get_gems(
        self,
        *,
        topic: str | None = None,
        languages: tuple[str, ...] = (),
        length_bucket: str | None = None,
        experience_mode: str | None = None,
        min_craft_score: float = 7.5,
        min_breakout_ratio: float = 3.0,
        max_subscribers: int | None = 250_000,
        unwatched_only: bool = True,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[VideoWithContext], int]:
        return self._repo.list_feed(
            FeedQuery(
                topic=topic,
                languages=languages,
                length_bucket=length_bucket,
                experience_mode=experience_mode,
                min_craft_score=min_craft_score,
                min_breakout_ratio=min_breakout_ratio,
                max_subscribers=max_subscribers,
                unwatched_only=unwatched_only,
                unknown_channels_only=True,
                order_by="breakout",
                limit=limit,
                offset=offset,
            )
        )

    def pick_video(
        self,
        *,
        topic: str | None = None,
        languages: tuple[str, ...] = (),
        length_bucket: str | None = None,
        experience_mode: str | None = None,
        min_craft_score: float | None = None,
        unknown_channels_only: bool = False,
    ) -> VideoWithContext:
        now = self._clock()
        avoid_since = (
            now - timedelta(days=self._pick_cooldown_days)
            if self._pick_cooldown_days > 0
            else None
        )
        effective_min_score = (
            min_craft_score if min_craft_score is not None else _DEFAULT_PICK_MIN_CRAFT_SCORE
        )
        base_query = FeedQuery(
            topic=topic,
            languages=languages,
            length_bucket=length_bucket,
            experience_mode=experience_mode,
            min_craft_score=effective_min_score,
            unwatched_only=True,
            unknown_channels_only=unknown_channels_only,
        )
        candidates = self._repo.list_pick_candidates(
            base_query, avoid_picked_since=avoid_since, pool_limit=5
        )
        if not candidates and min_craft_score is None:
            fallback_query = FeedQuery(
                topic=topic,
                languages=languages,
                length_bucket=length_bucket,
                experience_mode=experience_mode,
                min_craft_score=None,
                unwatched_only=True,
                unknown_channels_only=unknown_channels_only,
            )
            candidates = self._repo.list_pick_candidates(
                fallback_query, avoid_picked_since=avoid_since, pool_limit=5
            )
        if not candidates:
            raise NotFoundError("No matching unwatched video available for pick")

        weights = [max(0.5, (item.video.craft_score or 5.0) - 4.0) for item in candidates]
        chosen = self._rng.choices(candidates, weights=weights, k=1)[0]
        self._repo.record_pick(chosen.video.video_id, picked_at=now)
        return chosen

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

        now = self._clock()
        clean_note = note.strip() or None if note is not None else None
        fb_record = self._repo.set_feedback(
            video_id=clean_id,
            state=state,
            note=clean_note,
            updated_at=now,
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
        elif state == "loved":
            # Enqueue the creator's featured channels for 2-hop graph expansion on next sync
            self._repo.enqueue_hop(
                kind="featured_channel",
                value=channel_id,
                discovered_via="featured_hop",
                source_video_id=clean_id,
                created_at=now,
            )
            if trust_state == "discovered":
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

    def seed_default_sources(self) -> int:
        return self._repo.seed_default_sources()

    def get_stats(self) -> VideoStatsSnapshot:
        today_start = _utc_day_start(self._clock())
        return self._repo.get_stats(today_start=today_start)

    async def sync(
        self,
        *,
        max_quota_units: int | None = None,
        max_llm_judgements: int | None = None,
        max_search_probes: int | None = None,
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

        search_probe_cap = (
            max(0, max_search_probes)
            if max_search_probes is not None
            else self._max_search_probes_per_sync
        )

        run_id = self._repo.start_discovery_run(started_at)
        source_errors: list[str] = []
        sources_polled = 0
        search_probes_run = 0
        hops_expanded = 0
        candidates_found = 0
        new_candidates_count = 0
        stage1_passed_count = 0
        videos_scored = 0
        backlog_scored = 0
        videos_rejected = 0
        quota_used = 0

        try:
            if seed_defaults_if_empty and not self._repo.list_sources():
                self._repo.seed_default_sources()

            sources = self._repo.list_sources(enabled_only=True)
            seed_channel_ids = {s.value for s in sources if s.kind == "seed_channel"}

            # 1a. Poll zero-quota discovery sources (Lemmy, Lobste.rs, HN, Seed RSS)
            discovered_by_id: dict[str, DiscoveredCandidate] = {}
            for src in sources:
                if src.kind == "search_query":
                    continue
                polled_candidates, err = await self._poll_source(src)
                if err is not None:
                    source_errors.append(err)
                    continue
                sources_polled += 1
                self._repo.mark_source_polled(src.id, self._clock())
                for cand in polled_candidates:
                    if cand.video_id not in discovered_by_id:
                        discovered_by_id[cand.video_id] = cand

            # 1b. Expand queued 2-hop human recommendation graph (descriptions, comments, featured)
            pending_hops = self._repo.list_pending_hops(limit=_MAX_HOPS_PER_SYNC)
            for hop in pending_hops:
                hop_candidates, hop_quota, hop_err = await self._expand_hop(
                    hop, remaining_quota=max(0, quota_budget - quota_used)
                )
                quota_used += hop_quota
                if hop_err is not None:
                    source_errors.append(hop_err)
                    continue
                if hop_quota == 0 and hop.kind in {"handle", "featured_channel"}:
                    # Deferred until quota is available
                    continue
                hops_expanded += 1
                self._repo.mark_hop_processed(hop.id, processed_at=self._clock())
                for cand in hop_candidates:
                    if cand.video_id not in discovered_by_id:
                        discovered_by_id[cand.video_id] = cand

            # 1c. Rotating surgical search.list probes (100 units each, keeping Stage 1/2 headroom)
            affordable_probes = max(
                0,
                (quota_budget - quota_used - _SEARCH_RESERVE_QUOTA_UNITS)
                // _SEARCH_PROBE_QUOTA_COST,
            )
            probes_to_run = min(search_probe_cap, affordable_probes)
            if probes_to_run > 0:
                search_sources = self._repo.list_sources_for_rotation(
                    kind="search_query", limit=probes_to_run
                )
                published_after = started_at - timedelta(days=_SEARCH_LOOKBACK_DAYS)
                for src in search_sources:
                    if quota_budget - quota_used < _SEARCH_PROBE_QUOTA_COST:
                        break
                    try:
                        probe_cands = await self._youtube.search_videos(
                            src.value,
                            video_duration="long",
                            published_after=published_after,
                            max_results=50,
                        )
                        quota_used += _SEARCH_PROBE_QUOTA_COST
                        search_probes_run += 1
                        sources_polled += 1
                        self._repo.mark_source_polled(src.id, self._clock())
                        for cand in probe_cands:
                            if cand.video_id not in discovered_by_id:
                                discovered_by_id[cand.video_id] = cand
                    except UpstreamError as exc:
                        logger.warning("Search probe %r failed: %s", src.value, exc.message)
                        source_errors.append(f"search_query:{src.value}: {exc.message}")

            candidates_found = len(discovered_by_id)
            attempted_stage2_ids: set[str] = set()

            # 2. Skip already-known video IDs before touching YouTube Data API quota
            new_candidates: list[DiscoveredCandidate] = []
            if discovered_by_id and quota_used < quota_budget:
                existing_ids = self._repo.get_existing_video_ids(list(discovered_by_id.keys()))
                new_candidates = [
                    cand for vid, cand in discovered_by_id.items() if vid not in existing_ids
                ]
                new_candidates_count = len(new_candidates)

            # 3. Stage 1: Batch-fetch YouTube video & channel metadata for new candidates
            stage1_passing: list[Stage1Candidate] = []
            now = self._clock()
            if new_candidates and quota_used < quota_budget:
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
                            uploads_playlist_id=(
                                yt_channel.uploads_playlist_id if yt_channel else None
                            ),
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

            # 4. Stage 2: Select top fresh survivors and judge craft with Gemma-4
            remaining_quota_for_comments = max(0, quota_budget - quota_used)
            survivor_limit = min(llm_budget, remaining_quota_for_comments)
            survivors = select_stage1_survivors(stage1_passing, limit=survivor_limit)

            for survivor in survivors:
                if quota_used >= quota_budget or videos_scored >= llm_budget:
                    break
                yt_video = survivor.video
                attempted_stage2_ids.add(yt_video.video_id)
                scored_ok, was_rejected, used_units, score_err = (
                    await self._score_and_persist_video(
                        yt_video=yt_video,
                        yt_channel=survivor.channel,
                        metrics=survivor.metrics,
                        discovered_via=discovered_by_id[yt_video.video_id].discovered_via,
                        discovered_at=now,
                    )
                )
                quota_used += used_units
                if score_err is not None:
                    source_errors.append(score_err)
                    continue
                if scored_ok:
                    videos_scored += 1
                    if was_rejected:
                        videos_rejected += 1

            # 5. Backlog drain: use leftover LLM & quota budget on top unscored 'candidate' rows
            remaining_llm = llm_budget - videos_scored
            remaining_quota = quota_budget - quota_used
            if remaining_llm > 0 and remaining_quota >= 2:
                est_meta_batches = (
                    min(remaining_llm, remaining_quota) + _YT_BATCH_SIZE - 1
                ) // _YT_BATCH_SIZE
                backlog_limit = min(remaining_llm, max(0, remaining_quota - est_meta_batches))
                backlog_items = self._repo.list_unscored_candidates(
                    limit=backlog_limit,
                    exclude_video_ids=list(attempted_stage2_ids),
                )
                if backlog_items:
                    backlog_by_id = {item.video.video_id: item for item in backlog_items}
                    backlog_ids = list(backlog_by_id.keys())
                    fetched_backlog_by_id: dict[str, YouTubeVideoMeta] = {}
                    for idx in range(0, len(backlog_ids), _YT_BATCH_SIZE):
                        if quota_used >= quota_budget:
                            break
                        batch = backlog_ids[idx : idx + _YT_BATCH_SIZE]
                        for fetched_vid in await self._youtube.get_videos(batch):
                            fetched_backlog_by_id[fetched_vid.video_id] = fetched_vid
                        quota_used += 1

                    refresh_now = self._clock()
                    for item in backlog_items:
                        if quota_used >= quota_budget or videos_scored >= llm_budget:
                            break
                        vid = item.video.video_id
                        yt_video = fetched_backlog_by_id.get(vid)
                        if yt_video is None:
                            self._repo.update_video_status(vid, "rejected")
                            videos_rejected += 1
                            continue

                        stored_ch = item.channel
                        yt_channel = YouTubeChannelMeta(
                            channel_id=stored_ch.channel_id,
                            name=stored_ch.name,
                            subscriber_count=stored_ch.subscriber_count,
                            video_count=stored_ch.video_count,
                            published_at=stored_ch.published_at,
                            uploads_playlist_id=stored_ch.uploads_playlist_id,
                        )
                        metrics = compute_stage1_metrics(
                            yt_video,
                            yt_channel,
                            now=refresh_now,
                            preferred_languages=self._preferred_languages,
                        )
                        scored_ok, was_rejected, used_units, score_err = (
                            await self._score_and_persist_video(
                                yt_video=yt_video,
                                yt_channel=yt_channel,
                                metrics=metrics,
                                discovered_via=item.video.discovered_via,
                                discovered_at=item.video.discovered_at,
                            )
                        )
                        quota_used += used_units
                        if score_err is not None:
                            source_errors.append(score_err)
                            continue
                        if scored_ok:
                            videos_scored += 1
                            backlog_scored += 1
                            if was_rejected:
                                videos_rejected += 1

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
                search_probes_run=search_probes_run,
                hops_expanded=hops_expanded,
                backlog_scored=backlog_scored,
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

    async def _score_and_persist_video(
        self,
        *,
        yt_video: YouTubeVideoMeta,
        yt_channel: YouTubeChannelMeta | None,
        metrics: Stage1Metrics,
        discovered_via: str,
        discovered_at: datetime,
    ) -> tuple[bool, bool, int, str | None]:
        """Fetch top comments, run Gemma-4 craft judge, persist video, and enqueue 2-hop links."""
        quota_used = 0
        try:
            comments = await self._youtube.get_top_comments(yt_video.video_id, max_results=20)
            quota_used = 1
            judgement = await judge_video_craft(
                self._llm,
                yt_video,
                yt_channel,
                metrics,
                comments,
            )
        except UpstreamError as exc:
            logger.warning("Stage-2 scoring failed for %s: %s", yt_video.video_id, exc.message)
            return False, False, quota_used, f"score:{yt_video.video_id}: {exc.message}"

        scored_now = self._clock()
        is_slop_rejected = judgement.craft_score < _SLOP_REJECT_SCORE_FLOOR or (
            bool(judgement.slop_flags)
            and judgement.craft_score < _SLOP_FLAGGED_REJECT_SCORE_FLOOR
        )
        final_status = "rejected" if is_slop_rejected else "scored"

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
                discovered_at=discovered_at,
                scored_at=scored_now,
            )
        )
        self._repo.recompute_channel_avg_craft_score(yt_video.channel_id)
        self._enqueue_hops_from_video(yt_video, judgement, now=scored_now)
        return True, is_slop_rejected, quota_used, None

    def _enqueue_hops_from_video(
        self,
        video: YouTubeVideoMeta,
        judgement: CraftJudgement,
        *,
        now: datetime,
    ) -> None:
        """Enqueue 2-hop description and comment-recommended links for high-craft videos."""
        if judgement.craft_score < _HOP_MIN_CRAFT_SCORE or judgement.slop_flags:
            return

        for ref_vid in extract_youtube_video_ids_from_text(video.description)[:5]:
            if ref_vid != video.video_id:
                self._repo.enqueue_hop(
                    kind="video_id",
                    value=ref_vid,
                    discovered_via="description_hop",
                    source_video_id=video.video_id,
                    created_at=now,
                )

        desc_cids, desc_handles = extract_youtube_channel_refs_from_text(video.description)
        for cid in desc_cids[:5]:
            if cid != video.channel_id:
                self._repo.enqueue_hop(
                    kind="channel_id",
                    value=cid,
                    discovered_via="description_hop",
                    source_video_id=video.video_id,
                    created_at=now,
                )
        for handle in desc_handles[:5]:
            self._repo.enqueue_hop(
                kind="handle",
                value=handle,
                discovered_via="description_hop",
                source_video_id=video.video_id,
                created_at=now,
            )

        for rec in judgement.recommended_channels[:3]:
            clean = rec.strip()
            if not clean:
                continue
            if clean.startswith("UC") and len(clean) >= 20 and " " not in clean:
                if clean != video.channel_id:
                    self._repo.enqueue_hop(
                        kind="channel_id",
                        value=clean,
                        discovered_via="comment_hop",
                        source_video_id=video.video_id,
                        created_at=now,
                    )
            else:
                normalized_handle = clean.lstrip("@").replace(" ", "")
                if normalized_handle:
                    self._repo.enqueue_hop(
                        kind="handle",
                        value=f"@{normalized_handle}",
                        discovered_via="comment_hop",
                        source_video_id=video.video_id,
                        created_at=now,
                    )

    async def _expand_hop(
        self,
        hop: DiscoveryHopRecord,
        *,
        remaining_quota: int,
    ) -> tuple[list[DiscoveredCandidate], int, str | None]:
        try:
            if hop.kind == "video_id":
                return (
                    [
                        DiscoveredCandidate(
                            video_id=hop.value,
                            discovered_via=hop.discovered_via,
                        )
                    ],
                    0,
                    None,
                )

            if hop.kind == "channel_id":
                if self._rss is None:
                    return [], 0, None
                cands = await self._rss.fetch_channel_videos(hop.value)
                return (
                    [
                        DiscoveredCandidate(
                            video_id=c.video_id,
                            discovered_via=hop.discovered_via,
                            title_hint=c.title_hint,
                        )
                        for c in cands
                    ],
                    0,
                    None,
                )

            if hop.kind == "handle":
                if remaining_quota < 1:
                    return [], 0, None
                resolved_cid = await self._youtube.resolve_channel_handle(hop.value)
                if not resolved_cid or self._rss is None:
                    return [], 1, None
                cands = await self._rss.fetch_channel_videos(resolved_cid)
                return (
                    [
                        DiscoveredCandidate(
                            video_id=c.video_id,
                            discovered_via=hop.discovered_via,
                            title_hint=c.title_hint,
                        )
                        for c in cands
                    ],
                    1,
                    None,
                )

            if hop.kind == "featured_channel":
                if remaining_quota < 1:
                    return [], 0, None
                featured_cids = await self._youtube.get_featured_channels(hop.value)
                if not featured_cids or self._rss is None:
                    return [], 1, None
                collected: list[DiscoveredCandidate] = []
                for cid in featured_cids[:_MAX_FEATURED_CHANNELS_PER_HOP]:
                    try:
                        cands = await self._rss.fetch_channel_videos(cid)
                        for c in cands:
                            collected.append(
                                DiscoveredCandidate(
                                    video_id=c.video_id,
                                    discovered_via=hop.discovered_via,
                                    title_hint=c.title_hint,
                                )
                            )
                    except UpstreamError as exc:
                        logger.warning("Featured channel RSS %s failed: %s", cid, exc.message)
                return collected, 1, None

            return [], 0, None
        except UpstreamError as exc:
            logger.warning("2-hop expansion %s:%s failed: %s", hop.kind, hop.value, exc.message)
            return [], 0, f"hop:{hop.kind}:{hop.value}: {exc.message}"

    async def _poll_source(
        self, source: DiscoverySourceRecord
    ) -> tuple[list[DiscoveredCandidate], str | None]:
        try:
            if source.kind == "lemmy":
                if self._lemmy is None:
                    return [], None
                return await self._lemmy.fetch_community_videos(source.value), None
            if source.kind == "lobsters":
                if self._lobsters is None:
                    return [], None
                try:
                    min_score = int(source.value)
                except ValueError:
                    min_score = 5
                return await self._lobsters.fetch_videos(min_score=min_score), None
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
    if kind == "lemmy":
        comm_name, instance = parse_lemmy_community_ref(clean)
        if not comm_name:
            raise DomainError("Lemmy community name cannot be empty")
        return f"{comm_name}@{instance}"
    if kind in {"hn", "lobsters"}:
        label = "HN" if kind == "hn" else "Lobste.rs"
        example = "30" if kind == "hn" else "5"
        try:
            threshold = int(clean)
        except ValueError as exc:
            raise DomainError(
                f"{label} source value must be a minimum score integer (e.g. '{example}')"
            ) from exc
        if threshold < 0:
            raise DomainError(f"{label} minimum score must be non-negative")
        return str(threshold)
    return clean
