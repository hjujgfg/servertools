from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from servertools.core.exceptions import NotFoundError
from servertools.core.llm import LLMClient
from servertools.domains.videos.clients import YouTubeClient, extract_video_id
from servertools.domains.videos.repository import (
    FeedQuery,
    VideoChannelRecord,
    VideoFeedbackRecord,
    VideoRecord,
    VideoRepository,
    VideoWithContext,
)
from servertools.domains.videos.scoring import compute_stage1_metrics, judge_video_craft

_SLOP_REJECT_SCORE_FLOOR = 4.0
_SLOP_FLAGGED_REJECT_SCORE_FLOOR = 5.0


@dataclass(frozen=True)
class FeedbackOutcome:
    record: VideoFeedbackRecord
    channel_trust_state: str
    channel_auto_blocked: bool = False


class VideoDiscoveryService:
    """HTTP-agnostic business logic for anti-slop YouTube video discovery and scoring."""

    def __init__(
        self,
        *,
        repository: VideoRepository,
        youtube_client: YouTubeClient,
        llm_client: LLMClient,
        preferred_languages: Sequence[str] = ("en", "ru"),
        slop_auto_block_threshold: int = 2,
        love_auto_trust_threshold: int = 2,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._repo = repository
        self._youtube = youtube_client
        self._llm = llm_client
        self._preferred_languages = tuple(
            lang.strip().lower() for lang in preferred_languages if lang.strip()
        )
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
