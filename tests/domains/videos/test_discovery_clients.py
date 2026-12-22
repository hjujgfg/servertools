import asyncio

import httpx
import pytest

from servertools.core.exceptions import UpstreamError
from servertools.domains.videos.clients import (
    HnDiscoveryClient,
    LemmyDiscoveryClient,
    LobstersDiscoveryClient,
    YouTubeRssClient,
    extract_youtube_video_ids_from_text,
    parse_hn_hits,
    parse_lemmy_community_ref,
    parse_lemmy_posts,
    parse_lobsters_stories,
    parse_youtube_rss_xml,
)

_SAMPLE_YT_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns:yt="http://www.youtube.com/xml/schemas/2015"
      xmlns="http://www.w3.org/2005/Atom">
  <title>LEMMiNO</title>
  <entry>
    <yt:videoId>uFI5WpK2sgg</yt:videoId>
    <title>Shouting at Stars</title>
  </entry>
  <entry>
    <yt:videoId>uFI5WpK2sgg</yt:videoId>
    <title>Duplicate entry</title>
  </entry>
  <entry>
    <yt:videoId>bad</yt:videoId>
    <title>Invalid ID</title>
  </entry>
</feed>
"""


def test_extract_youtube_video_ids_from_text() -> None:
    blob = (
        "Watch https://www.youtube.com/watch?v=abc_DEF-123&amp;feature=share "
        "and https://youtu.be/xyz98765432?t=5 and dup https://m.youtube.com/watch?v=abc_DEF-123"
    )
    assert extract_youtube_video_ids_from_text(blob) == ["abc_DEF-123", "xyz98765432"]


def test_parse_youtube_rss_xml() -> None:
    cands = parse_youtube_rss_xml(_SAMPLE_YT_RSS)
    assert len(cands) == 1
    assert cands[0].video_id == "uFI5WpK2sgg"
    assert cands[0].discovered_via == "seed_rss"
    assert cands[0].title_hint == "Shouting at Stars"


def test_parse_youtube_rss_xml_invalid_raises() -> None:
    with pytest.raises(UpstreamError, match="YouTube RSS XML"):
        parse_youtube_rss_xml("<broken xml")


def test_youtube_rss_client_fetches_channel() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("channel_id") == "UCRcgy6GzDeccI7dkbbBna3Q"
        return httpx.Response(200, text=_SAMPLE_YT_RSS)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = YouTubeRssClient(http_client=http)
            cands = await client.fetch_channel_videos("UCRcgy6GzDeccI7dkbbBna3Q")
        assert [c.video_id for c in cands] == ["uFI5WpK2sgg"]

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("mealtimevideos", ("mealtimevideos", "lemmy.world")),
        ("c/documentaries@lemmy.ml", ("documentaries", "lemmy.ml")),
        ("/c/VideoEssays@LEMMY.WORLD", ("VideoEssays", "lemmy.world")),
    ],
)
def test_parse_lemmy_community_ref(raw: str, expected: tuple[str, str]) -> None:
    assert parse_lemmy_community_ref(raw) == expected


def test_parse_lemmy_posts_skips_removed_and_featured() -> None:
    payload = {
        "posts": [
            {
                "post": {
                    "name": "Pinned community rules",
                    "url": "https://youtu.be/pinned12345",
                    "featured_community": True,
                    "removed": False,
                    "deleted": False,
                },
                "counts": {"score": 999},
            },
            {
                "post": {
                    "name": "Removed spam",
                    "url": "https://youtu.be/removed1234",
                    "removed": True,
                },
                "counts": {"score": 100},
            },
            {
                "post": {
                    "name": "Bronze Age Collapse doc",
                    "url": "https://www.youtube.com/watch?v=gem12345678",
                    "body": "",
                },
                "counts": {"score": 42},
            },
            {
                "post": {
                    "name": "Discussion referencing essay",
                    "url": None,
                    "body": "Watch https://youtu.be/gem22345678 for the full story",
                },
                "counts": {"score": 15},
            },
        ]
    }
    cands = parse_lemmy_posts(payload, community="documentaries", instance="lemmy.world")
    by_id = {c.video_id: c for c in cands}
    assert set(by_id) == {"gem12345678", "gem22345678"}
    assert by_id["gem12345678"].discovered_via == "lemmy:documentaries@lemmy.world"
    assert by_id["gem12345678"].score_hint == 42


def test_lemmy_discovery_client_fetches_custom_instance() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "lemmy.ml"
        assert request.url.path == "/api/v3/post/list"
        assert request.url.params.get("community_name") == "videoessays"
        return httpx.Response(
            200,
            json={
                "posts": [
                    {
                        "post": {
                            "name": "Persian Wind Tower",
                            "url": "https://youtu.be/abc_DEF-123",
                        },
                        "counts": {"score": 18},
                    }
                ]
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LemmyDiscoveryClient(http_client=http)
            cands = await client.fetch_community_videos("c/videoessays@lemmy.ml", limit=20)
        assert len(cands) == 1
        assert cands[0].video_id == "abc_DEF-123"
        assert cands[0].discovered_via == "lemmy:videoessays@lemmy.ml"

    asyncio.run(_run())


def test_lobsters_discovery_client_filters_score_and_dedupes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/t/video.json":
            return httpx.Response(
                200,
                json=[
                    {
                        "title": "How I made a custom game engine",
                        "url": "https://www.youtube.com/watch?v=lob12345678",
                        "score": 20,
                    },
                    {
                        "title": "Low score video",
                        "url": "https://youtu.be/low12345678",
                        "score": 2,
                    },
                ],
            )
        return httpx.Response(
            200,
            json=[
                {
                    "title": "Duplicate higher score",
                    "url": "https://youtu.be/lob12345678",
                    "score": 35,
                },
                {
                    "title": "Kernel debugging deep dive",
                    "url": "https://www.youtube.com/watch?v=lob22345678",
                    "score": 14,
                },
            ],
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LobstersDiscoveryClient(http_client=http)
            cands = await client.fetch_videos(min_score=5)
        by_id = {c.video_id: c for c in cands}
        assert set(by_id) == {"lob12345678", "lob22345678"}
        assert by_id["lob12345678"].score_hint == 35
        assert by_id["lob12345678"].discovered_via == "lobsters"

    asyncio.run(_run())


def test_parse_lobsters_stories_handles_non_list() -> None:
    assert parse_lobsters_stories({}) == []


def test_hn_discovery_client_filters_points_and_dedupes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params.get("query")
        if query == "youtube.com":
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "title": "Great systems talk",
                            "url": "https://www.youtube.com/watch?v=hn123456789",
                            "points": 145,
                        },
                        {
                            "title": "Low score link",
                            "url": "https://www.youtube.com/watch?v=low12345678",
                            "points": 12,
                        },
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "hits": [
                    {
                        "title": "Duplicate higher score",
                        "url": "https://youtu.be/hn123456789",
                        "points": 210,
                    },
                    {
                        "title": "Another gem",
                        "url": "https://youtu.be/hn223456789",
                        "points": 60,
                    },
                ]
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = HnDiscoveryClient(http_client=http)
            cands = await client.fetch_videos(min_points=30, limit=20)
        by_id = {c.video_id: c for c in cands}
        assert set(by_id) == {"hn123456789", "hn223456789"}
        assert by_id["hn123456789"].score_hint == 210
        assert by_id["hn123456789"].discovered_via == "hn"

    asyncio.run(_run())


def test_parse_hn_hits_handles_non_list() -> None:
    assert parse_hn_hits({}) == []
