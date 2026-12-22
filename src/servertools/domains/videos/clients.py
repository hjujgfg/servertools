import html
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

import httpx

from servertools.core.exceptions import DomainError, UpstreamError

_YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
_YOUTUBE_RSS_URL = "https://www.youtube.com/feeds/videos.xml"
_LEMMY_DEFAULT_INSTANCE = "lemmy.world"
_LOBSTERS_BASE_URL = "https://lobste.rs"
_HN_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search_by_date"
_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_YT_NS = "{http://www.youtube.com/xml/schemas/2015}"
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_URL_IN_TEXT_RE = re.compile(
    r"https?://(?:(?:www|m|music)\.)?"
    r"(?:youtube\.com/(?:watch\?[^\s\"'<>]*?v=|shorts/|embed/|live/|v/)|youtu\.be/)"
    r"([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)
_YOUTUBE_CHANNEL_ID_IN_TEXT_RE = re.compile(
    r"https?://(?:(?:www|m)\.)?youtube\.com/channel/(UC[A-Za-z0-9_-]{20,26})(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)
_YOUTUBE_HANDLE_IN_TEXT_RE = re.compile(
    r"https?://(?:(?:www|m)\.)?youtube\.com/(@[A-Za-z0-9._-]{3,30})(?![A-Za-z0-9._-])",
    re.IGNORECASE,
)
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


@dataclass(frozen=True)
class DiscoveredCandidate:
    video_id: str
    discovered_via: str
    title_hint: str | None = None
    score_hint: int | None = None


class YouTubeClient(Protocol):
    async def get_videos(self, video_ids: Sequence[str]) -> list[YouTubeVideoMeta]: ...

    async def get_channels(self, channel_ids: Sequence[str]) -> list[YouTubeChannelMeta]: ...

    async def get_top_comments(
        self, video_id: str, *, max_results: int = 20
    ) -> list[YouTubeComment]: ...

    async def search_videos(
        self,
        query: str,
        *,
        video_duration: str = "long",
        published_after: datetime | None = None,
        max_results: int = 50,
        relevance_language: str | None = None,
    ) -> list[DiscoveredCandidate]: ...

    async def get_featured_channels(self, channel_id: str) -> list[str]: ...

    async def resolve_channel_handle(self, handle: str) -> str | None: ...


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

    async def search_videos(
        self,
        query: str,
        *,
        video_duration: str = "long",
        published_after: datetime | None = None,
        max_results: int = 50,
        relevance_language: str | None = None,
    ) -> list[DiscoveredCandidate]:
        clean_q = query.strip()
        if not clean_q:
            return []
        params: dict[str, Any] = {
            "part": "snippet",
            "type": "video",
            "q": clean_q,
            "order": "relevance",
            "maxResults": max(1, min(max_results, 50)),
        }
        if video_duration in {"short", "medium", "long"}:
            params["videoDuration"] = video_duration
        if published_after is not None:
            utc_dt = (
                published_after.astimezone(UTC)
                if published_after.tzinfo is not None
                else published_after.replace(tzinfo=UTC)
            )
            params["publishedAfter"] = utc_dt.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
        if relevance_language:
            params["relevanceLanguage"] = relevance_language.strip().lower()

        payload = await self._get("search", params)
        if not payload:
            return []

        seen: set[str] = set()
        results: list[DiscoveredCandidate] = []
        for item in payload.get("items", []):
            if not isinstance(item, dict):
                continue
            vid = str(item.get("id", {}).get("videoId") or "").strip()
            if not vid or not _VIDEO_ID_RE.fullmatch(vid) or vid in seen:
                continue
            seen.add(vid)
            title = str(item.get("snippet", {}).get("title") or "").strip() or None
            results.append(
                DiscoveredCandidate(
                    video_id=vid,
                    discovered_via="search_probe",
                    title_hint=title,
                )
            )
        return results

    async def get_featured_channels(self, channel_id: str) -> list[str]:
        clean_id = channel_id.strip()
        if not clean_id:
            return []
        payload = await self._get(
            "channelSections",
            {
                "part": "contentDetails",
                "channelId": clean_id,
            },
            allow_error_reasons=frozenset({"channelNotFound", "channelClosed"}),
        )
        if not payload:
            return []

        seen: set[str] = set()
        featured: list[str] = []
        for item in payload.get("items", []):
            if not isinstance(item, dict):
                continue
            channels = item.get("contentDetails", {}).get("channels")
            if not isinstance(channels, list):
                continue
            for cid in channels:
                clean_cid = str(cid or "").strip()
                if clean_cid and clean_cid != clean_id and clean_cid not in seen:
                    seen.add(clean_cid)
                    featured.append(clean_cid)
        return featured

    async def resolve_channel_handle(self, handle: str) -> str | None:
        clean = handle.strip().lstrip("@")
        if not clean:
            return None
        payload = await self._get(
            "channels",
            {
                "part": "id",
                "forHandle": clean,
                "maxResults": 1,
            },
        )
        if not payload:
            return None
        items = payload.get("items")
        if isinstance(items, list) and items and isinstance(items[0], dict):
            cid = str(items[0].get("id") or "").strip()
            return cid or None
        return None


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


class YouTubeRssDiscoveryClient(Protocol):
    async def fetch_channel_videos(self, channel_id: str) -> list[DiscoveredCandidate]: ...


class LemmyDiscoveryProtocol(Protocol):
    async def fetch_community_videos(
        self, community: str, *, limit: int = 40
    ) -> list[DiscoveredCandidate]: ...


class LobstersDiscoveryProtocol(Protocol):
    async def fetch_videos(self, *, min_score: int = 5) -> list[DiscoveredCandidate]: ...


class HnDiscoveryProtocol(Protocol):
    async def fetch_videos(
        self, *, min_points: int = 30, limit: int = 50, lookback_days: int = 14
    ) -> list[DiscoveredCandidate]: ...


def extract_youtube_video_ids_from_text(text: str | None) -> list[str]:
    """Extract unique 11-char YouTube video IDs from URLs embedded in text or HTML."""
    if not text:
        return []
    unescaped = html.unescape(text)
    seen: set[str] = set()
    ids: list[str] = []
    for match in _YOUTUBE_URL_IN_TEXT_RE.finditer(unescaped):
        vid = match.group(1)
        if vid not in seen:
            seen.add(vid)
            ids.append(vid)
    return ids


def extract_youtube_channel_refs_from_text(text: str | None) -> tuple[list[str], list[str]]:
    """Extract unique YouTube channel IDs (UC...) and @handles from URLs in text."""
    if not text:
        return [], []
    unescaped = html.unescape(text)
    channel_ids: list[str] = []
    seen_ids: set[str] = set()
    for match in _YOUTUBE_CHANNEL_ID_IN_TEXT_RE.finditer(unescaped):
        cid = match.group(1)
        if cid not in seen_ids:
            seen_ids.add(cid)
            channel_ids.append(cid)

    handles: list[str] = []
    seen_handles: set[str] = set()
    for match in _YOUTUBE_HANDLE_IN_TEXT_RE.finditer(unescaped):
        handle = match.group(1)
        key = handle.lower()
        if key not in seen_handles:
            seen_handles.add(key)
            handles.append(handle)
    return channel_ids, handles


def parse_youtube_rss_xml(
    xml_text: str, *, discovered_via: str = "seed_rss"
) -> list[DiscoveredCandidate]:
    """Parse a YouTube channel Atom feed into discovered video candidates."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise UpstreamError("Failed to parse YouTube RSS XML") from exc

    seen: set[str] = set()
    results: list[DiscoveredCandidate] = []
    for entry in root.findall(f"{_ATOM_NS}entry"):
        vid_el = entry.find(f"{_YT_NS}videoId")
        video_id = (vid_el.text or "").strip() if vid_el is not None else ""
        if not video_id or not _VIDEO_ID_RE.fullmatch(video_id) or video_id in seen:
            continue
        seen.add(video_id)
        title_el = entry.find(f"{_ATOM_NS}title")
        title = (title_el.text or "").strip() if title_el is not None else None
        results.append(
            DiscoveredCandidate(
                video_id=video_id,
                discovered_via=discovered_via,
                title_hint=title or None,
            )
        )
    return results


def parse_lemmy_community_ref(raw: str) -> tuple[str, str]:
    """Parse 'mealtimevideos' or 'c/mealtimevideos@lemmy.world' into (community, instance)."""
    clean = raw.strip()
    if clean.lower().startswith("/c/"):
        clean = clean[3:]
    elif clean.lower().startswith("c/"):
        clean = clean[2:]
    clean = clean.strip("/")
    if "@" in clean:
        comm, instance = clean.split("@", 1)
        return comm.strip(), (instance.strip().lower() or _LEMMY_DEFAULT_INSTANCE)
    return clean, _LEMMY_DEFAULT_INSTANCE


def parse_lemmy_posts(
    payload: dict[str, Any], *, community: str, instance: str = _LEMMY_DEFAULT_INSTANCE
) -> list[DiscoveredCandidate]:
    """Extract YouTube video candidates from a Lemmy v3 /post/list JSON response."""
    posts = payload.get("posts")
    if not isinstance(posts, list):
        return []

    discovered_via = f"lemmy:{community}@{instance}"
    by_id: dict[str, DiscoveredCandidate] = {}
    for entry in posts:
        if not isinstance(entry, dict):
            continue
        post = entry.get("post")
        if not isinstance(post, dict):
            continue
        if post.get("removed") or post.get("deleted") or post.get("featured_community"):
            continue
        counts = entry.get("counts") or {}
        score = _safe_int(counts.get("score"), default=0) if isinstance(counts, dict) else 0
        title = str(post.get("name") or "").strip() or None
        blob = f"{post.get('url') or ''} {post.get('body') or ''}"
        for vid in extract_youtube_video_ids_from_text(blob):
            existing = by_id.get(vid)
            if existing is None or (existing.score_hint or 0) < score:
                by_id[vid] = DiscoveredCandidate(
                    video_id=vid,
                    discovered_via=discovered_via,
                    title_hint=title,
                    score_hint=score,
                )
    return list(by_id.values())


def parse_lobsters_stories(
    stories: Any, *, min_score: int = 5
) -> list[DiscoveredCandidate]:
    """Extract YouTube video candidates from a Lobste.rs JSON listing."""
    if not isinstance(stories, list):
        return []

    by_id: dict[str, DiscoveredCandidate] = {}
    for story in stories:
        if not isinstance(story, dict):
            continue
        score = _safe_int(story.get("score"), default=0)
        if score < min_score:
            continue
        title = str(story.get("title") or "").strip() or None
        blob = f"{story.get('url') or ''} {story.get('description') or ''}"
        for vid in extract_youtube_video_ids_from_text(blob):
            existing = by_id.get(vid)
            if existing is None or (existing.score_hint or 0) < score:
                by_id[vid] = DiscoveredCandidate(
                    video_id=vid,
                    discovered_via="lobsters",
                    title_hint=title,
                    score_hint=score,
                )
    return list(by_id.values())


def parse_hn_hits(
    payload: dict[str, Any], *, min_points: int = 30
) -> list[DiscoveredCandidate]:
    """Extract YouTube video candidates from an Algolia HN API response."""
    hits = payload.get("hits")
    if not isinstance(hits, list):
        return []

    by_id: dict[str, DiscoveredCandidate] = {}
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        points = _safe_int(hit.get("points"), default=0)
        if points < min_points:
            continue
        title = str(hit.get("title") or "").strip() or None
        blob = f"{hit.get('url') or ''} {hit.get('story_text') or ''}"
        for vid in extract_youtube_video_ids_from_text(blob):
            existing = by_id.get(vid)
            if existing is None or (existing.score_hint or 0) < points:
                by_id[vid] = DiscoveredCandidate(
                    video_id=vid,
                    discovered_via="hn",
                    title_hint=title,
                    score_hint=points,
                )
    return list(by_id.values())


class YouTubeRssClient:
    """Zero-quota YouTube channel Atom RSS client."""

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._http = http_client

    async def fetch_channel_videos(self, channel_id: str) -> list[DiscoveredCandidate]:
        clean_id = channel_id.strip()
        if not clean_id:
            return []
        try:
            response = await self._http.get(
                _YOUTUBE_RSS_URL,
                params={"channel_id": clean_id},
                headers={"User-Agent": "servertools/0.1"},
            )
        except httpx.HTTPError as exc:
            raise UpstreamError(f"YouTube RSS request failed ({type(exc).__name__})") from exc

        if response.is_error:
            raise UpstreamError(f"YouTube RSS request failed with HTTP {response.status_code}")

        return parse_youtube_rss_xml(response.text, discovered_via="seed_rss")


class LemmyDiscoveryClient:
    """Open Lemmy v3 API client for community-curated YouTube links (zero auth)."""

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._http = http_client

    async def fetch_community_videos(
        self, community: str, *, limit: int = 40
    ) -> list[DiscoveredCandidate]:
        comm_name, instance = parse_lemmy_community_ref(community)
        if not comm_name:
            return []

        clamped = max(1, min(limit, 50))
        url = f"https://{instance}/api/v3/post/list"
        try:
            response = await self._http.get(
                url,
                params={"community_name": comm_name, "sort": "Hot", "limit": clamped},
                headers={"User-Agent": "servertools/0.1"},
            )
        except httpx.HTTPError as exc:
            raise UpstreamError(f"Lemmy request failed ({type(exc).__name__})") from exc

        if response.is_error:
            raise UpstreamError(
                f"Lemmy {comm_name}@{instance} request failed with HTTP {response.status_code}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise UpstreamError(f"Lemmy {comm_name}@{instance} returned invalid JSON") from exc

        if not isinstance(payload, dict):
            raise UpstreamError(f"Lemmy {comm_name}@{instance} returned unexpected payload")
        return parse_lemmy_posts(payload, community=comm_name, instance=instance)


class LobstersDiscoveryClient:
    """Lobste.rs JSON API client (/t/video.json + /hottest.json) for technical deep dives."""

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._http = http_client

    async def fetch_videos(self, *, min_score: int = 5) -> list[DiscoveredCandidate]:
        by_id: dict[str, DiscoveredCandidate] = {}
        for path in ("/t/video.json", "/hottest.json"):
            try:
                response = await self._http.get(
                    f"{_LOBSTERS_BASE_URL}{path}",
                    headers={"User-Agent": "servertools/0.1"},
                )
            except httpx.HTTPError as exc:
                raise UpstreamError(f"Lobste.rs request failed ({type(exc).__name__})") from exc

            if response.is_error:
                raise UpstreamError(f"Lobste.rs {path} failed with HTTP {response.status_code}")

            try:
                payload = response.json()
            except ValueError as exc:
                raise UpstreamError(f"Lobste.rs {path} returned invalid JSON") from exc

            for cand in parse_lobsters_stories(payload, min_score=min_score):
                existing = by_id.get(cand.video_id)
                if existing is None or (existing.score_hint or 0) < (cand.score_hint or 0):
                    by_id[cand.video_id] = cand

        return list(by_id.values())


class HnDiscoveryClient:
    """Hacker News Algolia API client for discovering highly upvoted YouTube links."""

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._http = http_client

    async def fetch_videos(
        self, *, min_points: int = 30, limit: int = 50, lookback_days: int = 14
    ) -> list[DiscoveredCandidate]:
        clamped_limit = max(1, min(limit, 100))
        numeric_filters = [f"points>={max(0, min_points)}"]
        if lookback_days > 0:
            cutoff = int((datetime.now(UTC) - timedelta(days=lookback_days)).timestamp())
            numeric_filters.append(f"created_at_i>={cutoff}")
        filter_str = ",".join(numeric_filters)

        by_id: dict[str, DiscoveredCandidate] = {}
        for query in ("youtube.com", "youtu.be"):
            try:
                response = await self._http.get(
                    _HN_ALGOLIA_URL,
                    params={
                        "tags": "story",
                        "query": query,
                        "restrictSearchableAttributes": "url",
                        "numericFilters": filter_str,
                        "hitsPerPage": clamped_limit,
                    },
                    headers={"User-Agent": "servertools/0.1"},
                )
            except httpx.HTTPError as exc:
                raise UpstreamError(f"HN Algolia request failed ({type(exc).__name__})") from exc

            if response.is_error:
                raise UpstreamError(f"HN Algolia request failed with HTTP {response.status_code}")

            try:
                payload = response.json()
            except ValueError as exc:
                raise UpstreamError("HN Algolia returned invalid JSON") from exc

            if not isinstance(payload, dict):
                continue

            for cand in parse_hn_hits(payload, min_points=min_points):
                existing = by_id.get(cand.video_id)
                if existing is None or (existing.score_hint or 0) < (cand.score_hint or 0):
                    by_id[cand.video_id] = cand

        return list(by_id.values())

