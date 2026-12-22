import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from servertools.core.exceptions import UpstreamError
from servertools.core.llm import LLMClient
from servertools.domains.videos.clients import (
    YouTubeChannelMeta,
    YouTubeComment,
    YouTubeVideoMeta,
)

logger = logging.getLogger("servertools.videos.scoring")

VALID_SLOP_FLAGS: frozenset[str] = frozenset(
    {
        "ai_voice_suspected",
        "wiki_paraphrase",
        "clickbait_mismatch",
        "rage_bait",
        "listicle_filler",
        "content_farm",
    }
)
VALID_EXPERIENCE_MODES: frozenset[str] = frozenset({"visual", "listening", "hybrid"})

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_TOPIC_CLEAN_RE = re.compile(r"[^a-z0-9-]+")
_LANG_CODE_RE = re.compile(r"^[a-z]{2,3}$")

_MAX_DESCRIPTION_CHARS = 3000
_MAX_COMMENT_CHARS = 280
_MAX_COMMENTS_IN_PROMPT = 20

CRAFT_JUDGE_SYSTEM_PROMPT = """\
You are an editorial craft judge for an anti-slop YouTube discovery feed.
Your job is to separate high-craft, original, deeply researched long-form videos \
(investigative documentaries, thoughtful video essays, engineering/cybersecurity breakdowns, \
obscure history, compelling narrative deep dives) from low-effort slop \
(AI-generated scripts/voiceovers, Wikipedia paraphrases, clickbait padding, rage-bait, \
generic listicles, or high-frequency content farms).

Evaluate using all signals provided:
- Metadata & ratios (breakout_ratio = views/subs; tiny channels with huge breakout + high \
like_ratio are often hidden gems, unless comments expose clickbait/AI slop).
- Description (timestamps/chapters, primary source links, research citations, production credits \
are strong craft signals).
- Viewer comments (viewers quickly spot AI voiceovers, recycled Wikipedia scripts, clickbait \
mismatch, or praise 3D animations/maps/visuals vs. great audio-only listening).

Return ONLY a single valid JSON object (no markdown fences, no commentary) with this exact schema:
{
  "craft_score": 8.5,
  "slop_flags": [],
  "pitch": "Two-sentence spoiler-free hook explaining what makes this video compelling.",
  "why_notable": "Concise rationale citing concrete signals (ratios, sources, comments).",
  "language": "en",
  "topics": ["cybersecurity", "state-sponsored-hacks"],
  "experience_mode": "visual",
  "recommended_channels": []
}

Field rules:
- craft_score: float from 0.0 to 10.0 (9-10 = masterpiece/rare gem, 7-8.9 = genuinely high craft, \
5-6.9 = decent/mixed, <5 = low effort or slop).
- slop_flags: array containing ONLY values from: \
["ai_voice_suspected", "wiki_paraphrase", "clickbait_mismatch", "rage_bait", \
"listicle_filler", "content_farm"]. Use [] if clean.
- pitch: 1-2 spoiler-free sentences describing the subject and why it is worth watching.
- why_notable: 1 concise sentence citing specific evidence from metrics, description, or comments.
- language: ISO 639-1 2-letter lowercase code (e.g. "en", "ru", "uk", "de") for the primary spoken \
language (note if comments indicate an auto-dubbed mismatch).
- topics: 2-5 normalized lowercase hyphenated tags (e.g. "cybersecurity", "internet-mystery", \
"engineering-disaster", "history", "science", "true-crime", "geopolitics", "media-essay").
- experience_mode: exactly one of "visual" (relies on 3D animations, maps, diagrams, editing), \
"listening" (works great audio-only while walking/cooking), or "hybrid" (good either way).
- recommended_channels: optional array of up to 3 YouTube channel handles (e.g. "@LEMMiNO") or \
distinct channel names explicitly recommended by viewers in comments ("if you liked this, check \
out..."). Use [] if none are mentioned.
"""


@dataclass(frozen=True)
class Stage1Metrics:
    length_bucket: str
    language: str | None
    breakout_ratio: float | None
    like_ratio: float
    comment_ratio: float
    cadence_score: float
    pre_score: float


@dataclass(frozen=True)
class Stage1Candidate:
    video: YouTubeVideoMeta
    channel: YouTubeChannelMeta | None
    metrics: Stage1Metrics
    channel_trust_state: str = "discovered"


@dataclass(frozen=True)
class CraftJudgement:
    craft_score: float
    slop_flags: tuple[str, ...]
    pitch: str
    why_notable: str
    language: str | None
    topics: tuple[str, ...]
    experience_mode: str
    recommended_channels: tuple[str, ...] = ()


def classify_length_bucket(duration_seconds: int) -> str:
    if duration_seconds < 900:
        return "bite"
    if duration_seconds < 2100:
        return "mealtime"
    if duration_seconds < 4500:
        return "deep_dive"
    return "feature"


def normalize_language(raw: str | None) -> str | None:
    if not raw:
        return None
    primary = raw.strip().lower().replace("_", "-").split("-")[0]
    if _LANG_CODE_RE.fullmatch(primary):
        return primary[:2] if len(primary) == 2 else primary
    return None


def compute_cadence_score(
    channel: YouTubeChannelMeta | None,
    *,
    now: datetime | None = None,
) -> float:
    """Return 0.0-1.0 favoring slow-burn creators (<=4 uploads/mo) over content farms."""
    if channel is None or channel.video_count is None or channel.published_at is None:
        return 0.5

    ref_now = now or datetime.now(UTC)
    age_seconds = max((ref_now - channel.published_at).total_seconds(), 0.0)
    age_months = max(age_seconds / (30.4375 * 86400.0), 1.0)
    uploads_per_month = channel.video_count / age_months

    if uploads_per_month <= 4.0:
        return 1.0
    if uploads_per_month >= 30.0:
        return 0.0
    return round(1.0 - (uploads_per_month - 4.0) / 26.0, 4)


def compute_stage1_metrics(
    video: YouTubeVideoMeta,
    channel: YouTubeChannelMeta | None,
    *,
    now: datetime | None = None,
    preferred_languages: Sequence[str] = ("en", "ru"),
) -> Stage1Metrics:
    views = max(video.views, 0)
    likes = max(video.likes, 0)
    comments = max(video.comments, 0)

    breakout_ratio: float | None = None
    if channel is not None and channel.subscriber_count is not None:
        breakout_ratio = round(views / max(channel.subscriber_count, 1), 4)

    like_ratio = round(likes / max(views, 1), 5) if views > 0 else 0.0
    comment_ratio = round(comments / max(views, 1), 5) if views > 0 else 0.0
    cadence_score = compute_cadence_score(channel, now=now)

    # Composite pre-score (0.0 - 10.0)
    if breakout_ratio is not None:
        breakout_pts = min(3.5, (math.log1p(max(breakout_ratio, 0.0)) / math.log1p(15.0)) * 3.5)
    else:
        breakout_pts = 1.0

    like_pts = min(3.5, (like_ratio / 0.08) * 3.5)
    comment_pts = min(1.5, (comment_ratio / 0.008) * 1.5)
    cadence_pts = cadence_score * 1.5

    raw_score = breakout_pts + like_pts + comment_pts + cadence_pts

    detected_lang = normalize_language(video.default_audio_language or video.default_language)
    preferred_set = {lang.strip().lower() for lang in preferred_languages if lang.strip()}
    if detected_lang and preferred_set and detected_lang not in preferred_set:
        raw_score *= 0.75

    pre_score = round(max(0.0, min(10.0, raw_score)), 3)

    return Stage1Metrics(
        length_bucket=classify_length_bucket(video.duration_seconds),
        language=detected_lang,
        breakout_ratio=breakout_ratio,
        like_ratio=like_ratio,
        comment_ratio=comment_ratio,
        cadence_score=cadence_score,
        pre_score=pre_score,
    )


def check_hard_prefilters(
    video: YouTubeVideoMeta,
    *,
    channel_trust_state: str = "discovered",
    min_duration_seconds: int = 600,
    require_embeddable: bool = False,
) -> list[str]:
    """Return deterministic rejection reasons (empty list means candidate passes Stage 1)."""
    reasons: list[str] = []
    if channel_trust_state == "blocked":
        reasons.append("blocked_channel")
    if video.is_live_or_upcoming:
        reasons.append("live_stream")
    if video.duration_seconds < min_duration_seconds:
        reasons.append("too_short")
    if require_embeddable and not video.embeddable:
        reasons.append("not_embeddable")
    return reasons


def select_stage1_survivors(
    candidates: Sequence[Stage1Candidate],
    *,
    limit: int = 25,
    breakout_threshold: float = 3.0,
) -> list[Stage1Candidate]:
    """Select top Stage-1 survivors while reserving slots for unknown-channel breakouts."""
    if limit <= 0 or not candidates:
        return []

    breakout_quota = max(1, int(round(limit * 0.4))) if limit > 1 else 0
    breakout_pool = sorted(
        (
            c
            for c in candidates
            if c.channel_trust_state == "discovered"
            and c.metrics.breakout_ratio is not None
            and c.metrics.breakout_ratio >= breakout_threshold
        ),
        key=lambda c: (c.metrics.breakout_ratio or 0.0, c.metrics.pre_score),
        reverse=True,
    )

    chosen: list[Stage1Candidate] = []
    chosen_ids: set[str] = set()

    for candidate in breakout_pool[:breakout_quota]:
        chosen.append(candidate)
        chosen_ids.add(candidate.video.video_id)

    by_pre_score = sorted(
        candidates,
        key=lambda c: (c.metrics.pre_score, c.metrics.like_ratio, c.metrics.breakout_ratio or 0.0),
        reverse=True,
    )
    for candidate in by_pre_score:
        if len(chosen) >= limit:
            break
        if candidate.video.video_id not in chosen_ids:
            chosen.append(candidate)
            chosen_ids.add(candidate.video.video_id)

    chosen.sort(key=lambda c: (c.metrics.pre_score, c.metrics.breakout_ratio or 0.0), reverse=True)
    return chosen


def format_craft_judge_prompt(
    video: YouTubeVideoMeta,
    channel: YouTubeChannelMeta | None,
    metrics: Stage1Metrics,
    comments: Sequence[YouTubeComment],
) -> str:
    subs_str = (
        f"{channel.subscriber_count:,}"
        if channel is not None and channel.subscriber_count is not None
        else "hidden/unknown"
    )
    vid_count_str = (
        f"{channel.video_count:,}"
        if channel is not None and channel.video_count is not None
        else "unknown"
    )
    breakout_str = (
        f"{metrics.breakout_ratio:.2f}x" if metrics.breakout_ratio is not None else "unknown"
    )
    duration_min = video.duration_seconds / 60.0

    description = video.description.strip()
    if len(description) > _MAX_DESCRIPTION_CHARS:
        description = description[:_MAX_DESCRIPTION_CHARS].rstrip() + "\n...[truncated]"

    lines = [
        f"Title: {video.title}",
        f"Channel: {channel.name if channel else video.channel_title} "
        f"(subscribers: {subs_str}, total_videos: {vid_count_str})",
        f"Published: {video.published_at.strftime('%Y-%m-%d')}",
        f"Duration: {duration_min:.1f} min ({metrics.length_bucket})",
        f"Metadata language: audio={video.default_audio_language or 'unknown'}, "
        f"default={video.default_language or 'unknown'}",
        f"Stats: views={video.views:,}, likes={video.likes:,}, comments={video.comments:,}",
        f"Stage-1 Ratios: breakout_ratio={breakout_str}, "
        f"like_ratio={metrics.like_ratio:.4f}, comment_ratio={metrics.comment_ratio:.4f}, "
        f"cadence_score={metrics.cadence_score:.2f}",
        "",
        "Description:",
        description or "(empty)",
        "",
        f"Top Viewer Comments ({min(len(comments), _MAX_COMMENTS_IN_PROMPT)}):",
    ]

    if not comments:
        lines.append("(no comments available or comments disabled)")
    else:
        for idx, comment in enumerate(comments[:_MAX_COMMENTS_IN_PROMPT], start=1):
            compact = " ".join(comment.text.split())
            if len(compact) > _MAX_COMMENT_CHARS:
                compact = compact[:_MAX_COMMENT_CHARS].rstrip() + "..."
            lines.append(f"{idx}. [{comment.likes} likes] {compact}")

    return "\n".join(lines)


def _extract_json_object(raw: str) -> dict[str, object]:
    cleaned = _CODE_FENCE_RE.sub("", raw.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in LLM response")

    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from LLM")
    return parsed


def _normalize_topic(raw_topic: str) -> str:
    slug = raw_topic.strip().lower().replace("_", "-").replace(" ", "-")
    slug = _TOPIC_CLEAN_RE.sub("", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    return slug


def parse_craft_judgement(
    raw: str,
    *,
    fallback_language: str | None = None,
) -> CraftJudgement:
    data = _extract_json_object(raw)

    raw_score = data.get("craft_score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
        raise ValueError("Missing or non-numeric craft_score")
    craft_score = round(max(0.0, min(10.0, float(raw_score))), 2)

    raw_mode = str(data.get("experience_mode") or "").strip().lower()
    if raw_mode not in VALID_EXPERIENCE_MODES:
        raise ValueError(f"Invalid experience_mode: {raw_mode!r}")

    pitch = str(data.get("pitch") or "").strip()
    if not pitch:
        raise ValueError("Missing non-empty pitch")

    why_notable = str(data.get("why_notable") or "").strip()
    if not why_notable:
        raise ValueError("Missing non-empty why_notable")

    raw_flags = data.get("slop_flags")
    slop_flags: list[str] = []
    if isinstance(raw_flags, list):
        for flag in raw_flags:
            norm = str(flag).strip().lower().replace("-", "_").replace(" ", "_")
            if norm in VALID_SLOP_FLAGS and norm not in slop_flags:
                slop_flags.append(norm)

    raw_topics = data.get("topics")
    topics: list[str] = []
    if isinstance(raw_topics, list):
        for item in raw_topics:
            slug = _normalize_topic(str(item))
            if slug and slug not in topics:
                topics.append(slug)
            if len(topics) >= 8:
                break

    language = normalize_language(str(data.get("language") or "")) or normalize_language(
        fallback_language
    )

    raw_recs = data.get("recommended_channels")
    recommended_channels: list[str] = []
    if isinstance(raw_recs, list):
        seen_recs: set[str] = set()
        for item in raw_recs:
            clean = str(item or "").strip().strip("\"'")
            if not clean:
                continue
            key = clean.lower()
            if key not in seen_recs:
                seen_recs.add(key)
                recommended_channels.append(clean)
            if len(recommended_channels) >= 3:
                break

    return CraftJudgement(
        craft_score=craft_score,
        slop_flags=tuple(slop_flags),
        pitch=pitch,
        why_notable=why_notable,
        language=language,
        topics=tuple(topics),
        experience_mode=raw_mode,
        recommended_channels=tuple(recommended_channels),
    )


async def judge_video_craft(
    llm_client: LLMClient,
    video: YouTubeVideoMeta,
    channel: YouTubeChannelMeta | None,
    metrics: Stage1Metrics,
    comments: Sequence[YouTubeComment],
) -> CraftJudgement:
    """Run Stage-2 Gemma-4 craft judgement with a single retry on malformed JSON."""
    user_prompt = format_craft_judge_prompt(video, channel, metrics, comments)
    last_error: Exception | None = None

    for attempt in range(2):
        prompt = (
            user_prompt
            if attempt == 0
            else (
                f"{user_prompt}\n\n"
                "IMPORTANT: Your previous response could not be parsed. "
                "Output ONLY a single valid JSON object matching the exact required schema."
            )
        )
        raw = await llm_client.complete(
            system=CRAFT_JUDGE_SYSTEM_PROMPT,
            user=prompt,
            max_tokens=512,
            temperature=0.2 if attempt == 0 else 0.0,
        )
        try:
            return parse_craft_judgement(raw, fallback_language=metrics.language)
        except ValueError as exc:
            last_error = exc
            logger.warning(
                "Craft judge JSON parse failed for %s (attempt %d): %s",
                video.video_id,
                attempt + 1,
                exc,
            )

    raise UpstreamError(f"LLM returned invalid craft judgement JSON: {last_error}")
