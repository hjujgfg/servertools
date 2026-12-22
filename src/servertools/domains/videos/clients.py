import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

import httpx

from servertools.core.exceptions import DomainError, UpstreamError

_YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_ISO8601_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)
_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
    }
)
_THUMBNAIL_PRIORITY = ("maxres", "standard", "high", "medium", "default")
_BATCH_SIZE = 50


@dataclass(frozen=True)
class YouTubeVideoMeta:
    video_id: str
    channel_id: str
    channel_title: str
    title: str
    description: str
    published_at: datetime
    duration_seconds: int
    thumbnail_url: str | None
    views: int
    likes: int
    comments: int
    default_audio_language: str | None = None
    default_language: str | None = None
    embeddable: bool = True
    live_broadcast_content: str = "none"
    is_live_or_upcoming: bool = False
    tags: tuple[str, ...] = ()

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


@dataclass(frozen=True)
class YouTubeChannelMeta:
    channel_id: str
    name: str
    subscriber_count: int | None
    video_count: int | None
    published_at: datetime | None
    uploads_playlist_id: str | None


@dataclass(frozen=True)
class YouTubeComment:
    author: str
    text: str
    likes: int = 0
    published_at: datetime | None = None


class YouTubeClient(Protocol):
    async def get_videos(self, video_ids: Sequence[str]) -> list[YouTubeVideoMeta]: ...

    async def get_channels(self, channel_ids: Sequence[str]) -> list[YouTubeChannelMeta]: ...

    async def get_top_comments(
        self, video_id: str, *, max_results: int = 20
    ) -> list[YouTubeComment]: ...


def extract_video_id(url_or_id: str) -> str:
    """Extract and validate an 11-character YouTube video ID from a URL or raw ID."""
    raw = url_or_id.strip()
    if not raw:
        raise DomainError("YouTube video URL or ID cannot be empty")

    if _VIDEO_ID_RE.fullmatch(raw):
        return raw

    candidate_url = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(candidate_url)
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        raise DomainError("Invalid YouTube video URL or ID")

    segments = [seg for seg in parsed.path.split("/") if seg]
    extracted: str | None = None

    if host in {"youtu.be", "www.youtu.be"}:
        if segments:
            extracted = segments[0]
    else:
        if parsed.path == "/watch" or (segments and segments[0] == "watch"):
            query_v = parse_qs(parsed.query).get("v")
            if query_v:
                extracted = query_v[0]
        elif len(segments) >= 2 and segments[0] in {"shorts", "embed", "live", "v"}:
            extracted = segments[1]

    if not extracted or not _VIDEO_ID_RE.fullmatch(extracted):
        raise DomainError("Could not extract a valid YouTube video ID from URL")
    return extracted


def parse_iso8601_duration(raw: str | None) -> int:
    """Parse an ISO-8601 YouTube duration string (e.g. PT1H23M45S) into total seconds."""
    if not raw:
        return 0
    match = _ISO8601_DURATION_RE.fullmatch(raw.strip())
    if not match:
        return 0
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _parse_iso_datetime(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


def _safe_int(value: Any, *, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _pick_thumbnail(thumbnails: Any) -> str | None:
    if not isinstance(thumbnails, dict):
        return None
    for key in _THUMBNAIL_PRIORITY:
        entry = thumbnails.get(key)
        if isinstance(entry, dict) and entry.get("url"):
            return str(entry["url"])
    return None


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            result.append(clean)
    return result


def _extract_youtube_error(response: httpx.Response) -> tuple[str | None, str]:
    try:
        payload = response.json()
    except ValueError:
        return None, f"HTTP {response.status_code}"

    if not isinstance(payload, dict):
        return None, f"HTTP {response.status_code}"

    err = payload.get("error")
    if not isinstance(err, dict):
        return None, f"HTTP {response.status_code}"

    message = str(err.get("message") or f"HTTP {response.status_code}")
    reason: str | None = None
    errors = err.get("errors")
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        raw_reason = errors[0].get("reason")
        if raw_reason:
            reason = str(raw_reason)
    return reason, message


class YouTubeDataClient:
    """Async YouTube Data API v3 client using header-based API key authentication."""

    def __init__(self, api_key: str, http_client: httpx.AsyncClient) -> None:
        self._api_key = api_key
        self._http = http_client

    async def _get(
        self,
        endpoint: str,
        params: dict[str, Any],
        *,
        allow_error_reasons: frozenset[str] = frozenset(),
    ) -> dict[str, Any] | None:
        if not self._api_key:
            raise UpstreamError("YOUTUBE_API_KEY is not configured")

        url = f"{_YOUTUBE_API_BASE}/{endpoint.lstrip('/')}"
        headers = {
            "X-Goog-Api-Key": self._api_key,
            "User-Agent": "servertools/0.1",
        }
        try:
            response = await self._http.get(url, params=params, headers=headers)
        except httpx.HTTPError as exc:
            raise UpstreamError(f"YouTube API request failed ({type(exc).__name__})") from exc

        if response.is_error:
            reason, message = _extract_youtube_error(response)
            if reason and reason in allow_error_reasons:
                return None
            detail = f"{reason}: {message}" if reason else message
            raise UpstreamError(f"YouTube API error ({response.status_code}): {detail}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise UpstreamError("YouTube API returned invalid JSON") from exc

        if not isinstance(payload, dict):
            raise UpstreamError("YouTube API returned unexpected response shape")
        return payload

    async def get_videos(self, video_ids: Sequence[str]) -> list[YouTubeVideoMeta]:
        unique_ids = _dedupe_preserve_order(video_ids)
        if not unique_ids:
            return []

        results: list[YouTubeVideoMeta] = []
        for idx in range(0, len(unique_ids), _BATCH_SIZE):
            batch = unique_ids[idx : idx + _BATCH_SIZE]
            payload = await self._get(
                "videos",
                {
                    "part": "snippet,contentDetails,statistics,status,liveStreamingDetails",
                    "id": ",".join(batch),
                    "maxResults": len(batch),
                },
            )
            if not payload:
                continue
            for item in payload.get("items", []):
                if not isinstance(item, dict):
                    continue
                parsed = _parse_video_item(item)
                if parsed is not None:
                    results.append(parsed)
        return results

    async def get_channels(self, channel_ids: Sequence[str]) -> list[YouTubeChannelMeta]:
        unique_ids = _dedupe_preserve_order(channel_ids)
        if not unique_ids:
            return []

        results: list[YouTubeChannelMeta] = []
        for idx in range(0, len(unique_ids), _BATCH_SIZE):
            batch = unique_ids[idx : idx + _BATCH_SIZE]
            payload = await self._get(
                "channels",
                {
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(batch),
                    "maxResults": len(batch),
                },
            )
            if not payload:
                continue
            for item in payload.get("items", []):
                if not isinstance(item, dict):
                    continue
                parsed = _parse_channel_item(item)
                if parsed is not None:
                    results.append(parsed)
        return results

    async def get_top_comments(
        self, video_id: str, *, max_results: int = 20
    ) -> list[YouTubeComment]:
        clamped = max(1, min(max_results, 100))
        payload = await self._get(
            "commentThreads",
            {
                "part": "snippet",
                "videoId": video_id,
                "order": "relevance",
                "maxResults": clamped,
                "textFormat": "plainText",
            },
            allow_error_reasons=frozenset({"commentsDisabled"}),
        )
        if not payload:
            return []

        comments: list[YouTubeComment] = []
        for item in payload.get("items", []):
            if not isinstance(item, dict):
                continue
            top = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
            if not isinstance(top, dict):
                continue
            text = str(top.get("textOriginal") or top.get("textDisplay") or "").strip()
            if not text:
                continue
            comments.append(
                YouTubeComment(
                    author=str(top.get("authorDisplayName") or "anonymous").strip(),
                    text=text,
                    likes=_safe_int(top.get("likeCount"), default=0),
                    published_at=_parse_iso_datetime(top.get("publishedAt")),
                )
            )
        return comments


def _parse_video_item(item: dict[str, Any]) -> YouTubeVideoMeta | None:
    video_id = str(item.get("id") or "").strip()
    snippet = item.get("snippet")
    if not video_id or not isinstance(snippet, dict):
        return None

    channel_id = str(snippet.get("channelId") or "").strip()
    title = str(snippet.get("title") or "").strip()
    if not channel_id or not title:
        return None

    content_details = item.get("contentDetails") or {}
    statistics = item.get("statistics") or {}
    status = item.get("status") or {}
    live_details = item.get("liveStreamingDetails")

    live_broadcast = str(snippet.get("liveBroadcastContent") or "none").lower()
    is_live_or_upcoming = live_broadcast in {"live", "upcoming"}
    if not is_live_or_upcoming and isinstance(live_details, dict):
        if live_details.get("concurrentViewers") is not None:
            is_live_or_upcoming = True
        elif (
            live_details.get("scheduledStartTime") is not None
            and live_details.get("actualEndTime") is None
        ):
            is_live_or_upcoming = True

    raw_tags = snippet.get("tags")
    tags = (
        tuple(str(t).strip() for t in raw_tags if str(t).strip())
        if isinstance(raw_tags, list)
        else ()
    )

    return YouTubeVideoMeta(
        video_id=video_id,
        channel_id=channel_id,
        channel_title=str(snippet.get("channelTitle") or "").strip() or channel_id,
        title=title,
        description=str(snippet.get("description") or ""),
        published_at=_parse_iso_datetime(snippet.get("publishedAt")) or datetime.now(UTC),
        duration_seconds=parse_iso8601_duration(content_details.get("duration")),
        thumbnail_url=_pick_thumbnail(snippet.get("thumbnails")),
        views=_safe_int(statistics.get("viewCount"), default=0),
        likes=_safe_int(statistics.get("likeCount"), default=0),
        comments=_safe_int(statistics.get("commentCount"), default=0),
        default_audio_language=(
            str(snippet["defaultAudioLanguage"]).strip()
            if snippet.get("defaultAudioLanguage")
            else None
        ),
        default_language=(
            str(snippet["defaultLanguage"]).strip() if snippet.get("defaultLanguage") else None
        ),
        embeddable=bool(status.get("embeddable", True)),
        live_broadcast_content=live_broadcast,
        is_live_or_upcoming=is_live_or_upcoming,
        tags=tags,
    )


def _parse_channel_item(item: dict[str, Any]) -> YouTubeChannelMeta | None:
    channel_id = str(item.get("id") or "").strip()
    snippet = item.get("snippet")
    if not channel_id or not isinstance(snippet, dict):
        return None

    statistics = item.get("statistics") or {}
    content_details = item.get("contentDetails") or {}
    related = content_details.get("relatedPlaylists") or {}

    hidden_subs = bool(statistics.get("hiddenSubscriberCount", False))
    sub_count = (
        None
        if hidden_subs or statistics.get("subscriberCount") is None
        else _safe_int(statistics.get("subscriberCount"), default=0)
    )
    vid_count = (
        None
        if statistics.get("videoCount") is None
        else _safe_int(statistics.get("videoCount"), default=0)
    )

    uploads = related.get("uploads")
    return YouTubeChannelMeta(
        channel_id=channel_id,
        name=str(snippet.get("title") or "").strip() or channel_id,
        subscriber_count=sub_count,
        video_count=vid_count,
        published_at=_parse_iso_datetime(snippet.get("publishedAt")),
        uploads_playlist_id=str(uploads).strip() if uploads else None,
    )
