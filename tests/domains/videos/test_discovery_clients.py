import asyncio

import httpx
import pytest

from servertools.core.exceptions import UpstreamError
from servertools.domains.videos.clients import (
    HnDiscoveryClient,
    RedditDiscoveryClient,
    YouTubeRssClient,
    extract_youtube_video_ids_from_text,
    parse_hn_hits,
    parse_reddit_json,
    parse_reddit_rss_xml,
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

_SAMPLE_REDDIT_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Deep dive into undersea cables [34:12]</title>
    <link href="https://www.reddit.com/r/mealtimevideos/comments/1/deep_dive/"/>
    <content type="html">&lt;a href="https://www.youtube.com/watch?v=abc_DEF-123&amp;amp;t=10"&gt;link&lt;/a&gt;</content>
  </entry>
  <entry>
    <title>Non-youtube post</title>
    <content type="html">&lt;a href="https://example.com/article"&gt;article&lt;/a&gt;</content>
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


def test_parse_reddit_json_skips_stickied_and_dedupes() -> None:
    payload = {
        "data": {
            "children": [
                {
                    "data": {
                        "stickied": True,
                        "title": "Pinned rules",
                        "url": "https://youtu.be/pinned12345",
                        "ups": 999,
                    }
                },
                {
                    "data": {
                        "stickied": False,
                        "title": "Great doc",
                        "url": "https://www.youtube.com/watch?v=gem12345678",
                        "ups": 420,
                    }
                },
                {
                    "data": {
                        "stickied": False,
                        "title": "Text post citing video",
                        "url": "https://www.reddit.com/r/videoessay/comments/2/",
                        "selftext": "Check out https://youtu.be/gem22345678",
                        "ups": 85,
                    }
                },
            ]
        }
    }
    cands = parse_reddit_json(payload, subreddit="r/videoessay")
    assert {c.video_id for c in cands} == {"gem12345678", "gem22345678"}
    assert all(c.discovered_via == "reddit:r/videoessay" for c in cands)
    by_id = {c.video_id: c for c in cands}
    assert by_id["gem12345678"].score_hint == 420


def test_reddit_client_falls_back_to_rss_on_403() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        assert "servertools:videos-discovery" in request.headers.get("user-agent", "")
        if request.url.path.endswith(".json"):
            return httpx.Response(403, text="Blocked")
        if request.url.path.endswith(".rss"):
            return httpx.Response(200, text=_SAMPLE_REDDIT_RSS)
        return httpx.Response(404)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = RedditDiscoveryClient(http_client=http)
            cands = await client.fetch_subreddit_videos("mealtimevideos", limit=25)
        assert seen_paths == ["/r/mealtimevideos/hot.json", "/r/mealtimevideos/.rss"]
        assert [c.video_id for c in cands] == ["abc_DEF-123"]
        assert cands[0].discovered_via == "reddit:r/mealtimevideos"

    asyncio.run(_run())


def test_parse_reddit_rss_xml_invalid_raises() -> None:
    with pytest.raises(UpstreamError, match="Reddit RSS XML"):
        parse_reddit_rss_xml("<bad", subreddit="mealtimevideos")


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
