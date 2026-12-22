import asyncio
from datetime import UTC, datetime

import httpx
import pytest

from servertools.core.exceptions import DomainError, UpstreamError
from servertools.domains.videos.clients import (
    YouTubeDataClient,
    extract_video_id,
    parse_iso8601_duration,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/watch?v=abc_DEF-123&t=42s", "abc_DEF-123"),
        ("https://youtu.be/abc_DEF-123?si=xyz", "abc_DEF-123"),
        ("youtu.be/abc_DEF-123", "abc_DEF-123"),
        ("https://www.youtube.com/shorts/abc_DEF-123", "abc_DEF-123"),
        ("https://www.youtube.com/embed/abc_DEF-123", "abc_DEF-123"),
        ("https://www.youtube.com/live/abc_DEF-123", "abc_DEF-123"),
    ],
)
def test_extract_video_id_valid(raw: str, expected: str) -> None:
    assert extract_video_id(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "too-short",
        "https://example.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?list=PL123",
        "https://youtu.be/bad",
    ],
)
def test_extract_video_id_invalid(raw: str) -> None:
    with pytest.raises(DomainError):
        extract_video_id(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("PT45S", 45),
        ("PT18M12S", 1092),
        ("PT1H23M45S", 5025),
        ("P1DT2H", 93600),
        ("PT0S", 0),
        (None, 0),
        ("INVALID", 0),
    ],
)
def test_parse_iso8601_duration(raw: str | None, expected: int) -> None:
    assert parse_iso8601_duration(raw) == expected


def test_youtube_client_uses_header_auth_and_parses_entities() -> None:
    seen_headers: list[httpx.Headers] = []
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers)
        seen_urls.append(str(request.url))
        if request.url.path.endswith("/videos"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "abc_DEF-123",
                            "snippet": {
                                "channelId": "UC12345",
                                "channelTitle": "Orthopraxia",
                                "title": "The Forgotten Cable Hack",
                                "description": "00:00 Intro\nPrimary court filing link...",
                                "publishedAt": "2026-11-10T12:00:00Z",
                                "thumbnails": {
                                    "high": {"url": "https://img/high.jpg"},
                                    "maxres": {"url": "https://img/maxres.jpg"},
                                },
                                "defaultAudioLanguage": "en-US",
                                "liveBroadcastContent": "none",
                                "tags": ["cybersecurity", "documentary"],
                            },
                            "contentDetails": {"duration": "PT42M10S"},
                            "statistics": {
                                "viewCount": "540000",
                                "likeCount": "43000",
                                "commentCount": "3100",
                            },
                            "status": {"embeddable": True},
                        }
                    ]
                },
            )
        if request.url.path.endswith("/channels"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "UC12345",
                            "snippet": {
                                "title": "Orthopraxia",
                                "publishedAt": "2024-01-15T00:00:00Z",
                            },
                            "statistics": {
                                "subscriberCount": "18000",
                                "videoCount": "12",
                                "hiddenSubscriberCount": False,
                            },
                            "contentDetails": {
                                "relatedPlaylists": {"uploads": "UU12345"},
                            },
                        }
                    ]
                },
            )
        if request.url.path.endswith("/commentThreads"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "snippet": {
                                "topLevelComment": {
                                    "snippet": {
                                        "authorDisplayName": "Viewer1",
                                        "textOriginal": "Incredible 3D timeline visuals!",
                                        "likeCount": 420,
                                        "publishedAt": "2026-11-11T09:00:00Z",
                                    }
                                }
                            }
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            client = YouTubeDataClient(api_key="super-secret-yt-key", http_client=http)
            videos = await client.get_videos(["abc_DEF-123", "abc_DEF-123"])
            channels = await client.get_channels(["UC12345"])
            comments = await client.get_top_comments("abc_DEF-123", max_results=15)

        assert len(videos) == 1
        assert videos[0].video_id == "abc_DEF-123"
        assert videos[0].duration_seconds == 2530
        assert videos[0].thumbnail_url == "https://img/maxres.jpg"
        assert videos[0].views == 540000
        assert videos[0].published_at == datetime(2026, 11, 10, 12, 0, tzinfo=UTC)

        assert len(channels) == 1
        assert channels[0].subscriber_count == 18000
        assert channels[0].uploads_playlist_id == "UU12345"

        assert len(comments) == 1
        assert comments[0].likes == 420
        assert "3D timeline" in comments[0].text

        # API key passed only via X-Goog-Api-Key header, never in query string
        assert len(seen_headers) == 3
        for headers in seen_headers:
            assert headers.get("x-goog-api-key") == "super-secret-yt-key"
        for url in seen_urls:
            assert "super-secret-yt-key" not in url
            assert "key=" not in url

    asyncio.run(_run())


def test_youtube_client_comments_disabled_returns_empty() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "error": {
                    "code": 403,
                    "message": (
                        "The video identified by the videoId parameter has disabled comments."
                    ),
                    "errors": [{"reason": "commentsDisabled"}],
                }
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = YouTubeDataClient(api_key="yt-key", http_client=http)
            comments = await client.get_top_comments("abc_DEF-123")
        assert comments == []

    asyncio.run(_run())


def test_youtube_client_batches_over_50_ids() -> None:
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params.get("id", "").split(",")
        batch_sizes.append(len(ids))
        return httpx.Response(200, json={"items": []})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = YouTubeDataClient(api_key="yt-key", http_client=http)
            await client.get_videos([f"vid_{i:07d}" for i in range(65)])
        assert batch_sizes == [50, 15]

    asyncio.run(_run())


def test_youtube_client_errors_do_not_leak_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "error": {
                    "code": 403,
                    "message": "Quota exceeded",
                    "errors": [{"reason": "quotaExceeded"}],
                }
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = YouTubeDataClient(api_key="secret-token-xyz", http_client=http)
            with pytest.raises(UpstreamError, match="quotaExceeded") as exc_info:
                await client.get_videos(["abc_DEF-123"])
        assert "secret-token-xyz" not in str(exc_info.value)

    asyncio.run(_run())


def test_youtube_client_missing_api_key_raises() -> None:
    async def _run() -> None:
        async with httpx.AsyncClient() as http:
            client = YouTubeDataClient(api_key="", http_client=http)
            with pytest.raises(UpstreamError, match="YOUTUBE_API_KEY"):
                await client.get_videos(["abc_DEF-123"])

    asyncio.run(_run())
