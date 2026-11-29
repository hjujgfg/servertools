import re
from dataclasses import dataclass
from html import unescape
from typing import Any, Protocol

import httpx

from servertools.core.exceptions import NotFoundError, UpstreamError

_LASTFM_BASE_URL = "https://ws.audioscrobbler.com/2.0/"
_READ_MORE_RE = re.compile(r"\s*<a\b[^>]*>Read more on Last\.fm</a>\.?\s*$", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class SimilarArtist:
    name: str
    match: float
    url: str | None = None


@dataclass(frozen=True)
class TrackInfo:
    name: str
    url: str | None = None


@dataclass(frozen=True)
class ArtistInfo:
    name: str
    bio: str
    tags: list[str]
    url: str | None = None


class MusicDiscoveryClient(Protocol):
    async def get_similar_artists(self, artist: str, limit: int = 25) -> list[SimilarArtist]: ...

    async def get_artist_info(self, artist: str) -> ArtistInfo: ...

    async def get_top_tracks(self, artist: str, limit: int = 10) -> list[TrackInfo]: ...

    async def get_user_top_artists(
        self, username: str, period: str = "3month", limit: int = 50
    ) -> list[str]: ...


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def clean_lastfm_bio(raw_summary: str) -> str:
    text = _READ_MORE_RE.sub("", raw_summary or "")
    text = _HTML_TAG_RE.sub("", text)
    return unescape(text).strip()


class LastFmClient:
    """Async Last.fm REST API client."""

    def __init__(self, api_key: str, http_client: httpx.AsyncClient) -> None:
        self._api_key = api_key
        self._http = http_client

    async def _request(self, method: str, **params: Any) -> dict[str, Any]:
        if not self._api_key:
            raise UpstreamError("LASTFM_API_KEY is not configured")

        query = {
            "method": method,
            "api_key": self._api_key,
            "format": "json",
            "autocorrect": 1,
            **params,
        }
        try:
            response = await self._http.get(_LASTFM_BASE_URL, params=query)
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
        except httpx.HTTPError as exc:
            raise UpstreamError(f"Last.fm request failed: {exc}") from exc
        except ValueError as exc:
            raise UpstreamError("Last.fm returned invalid JSON") from exc

        if "error" in payload:
            code = payload.get("error")
            message = str(payload.get("message") or "Unknown Last.fm error")
            if code == 6:
                raise NotFoundError(message)
            raise UpstreamError(f"Last.fm API error ({code}): {message}")

        return payload

    async def get_similar_artists(self, artist: str, limit: int = 25) -> list[SimilarArtist]:
        payload = await self._request("artist.getsimilar", artist=artist, limit=limit)
        raw_artists = _as_list(payload.get("similarartists", {}).get("artist"))
        results: list[SimilarArtist] = []
        for item in raw_artists:
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            try:
                match = float(item.get("match", 0.0))
            except (TypeError, ValueError):
                match = 0.0
            results.append(SimilarArtist(name=name, match=match, url=item.get("url")))
        return results

    async def get_artist_info(self, artist: str) -> ArtistInfo:
        payload = await self._request("artist.getinfo", artist=artist)
        artist_data = payload.get("artist")
        if not isinstance(artist_data, dict):
            raise NotFoundError(f"Artist '{artist}' not found")

        bio_summary = str(artist_data.get("bio", {}).get("summary", ""))
        raw_tags = _as_list(artist_data.get("tags", {}).get("tag"))
        tags = [str(tag.get("name", "")).strip() for tag in raw_tags if tag.get("name")]

        return ArtistInfo(
            name=str(artist_data.get("name") or artist),
            bio=clean_lastfm_bio(bio_summary),
            tags=tags,
            url=artist_data.get("url"),
        )

    async def get_top_tracks(self, artist: str, limit: int = 10) -> list[TrackInfo]:
        payload = await self._request("artist.gettoptracks", artist=artist, limit=limit)
        raw_tracks = _as_list(payload.get("toptracks", {}).get("track"))
        tracks: list[TrackInfo] = []
        for item in raw_tracks:
            name = str(item.get("name", "")).strip()
            if name:
                tracks.append(TrackInfo(name=name, url=item.get("url")))
        return tracks

    async def get_user_top_artists(
        self, username: str, period: str = "3month", limit: int = 50
    ) -> list[str]:
        payload = await self._request(
            "user.gettopartists", user=username, period=period, limit=limit
        )
        raw_artists = _as_list(payload.get("topartists", {}).get("artist"))
        return [
            name
            for item in raw_artists
            if (name := str(item.get("name", "")).strip())
        ]
