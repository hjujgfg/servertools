import asyncio
import logging
import re
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from servertools.core.exceptions import UpstreamError
from servertools.domains.music.mix_repository import (
    MusicEntityCacheRepository,
    normalize_artist_key,
)

logger = logging.getLogger("servertools.music.clients")

_MB_BASE_URL = "https://musicbrainz.org/ws/2"
_DEFAULT_SIMILAR_ARTISTS_ALGO = (
    "session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30"
)
_DEFAULT_SIMILAR_RECORDINGS_ALGO = (
    "session_based_days_7500_session_300_contribution_5_threshold_15_limit_50_skip_30"
)

_TTL_MB_HIT_SECONDS = 30 * 86400
_TTL_MB_PROFILE_SECONDS = 60 * 86400
_TTL_MB_MISS_SECONDS = 86400
_TTL_MB_TAG_SEARCH_SECONDS = 14 * 86400
_TTL_LB_LOOKUP_SECONDS = 30 * 86400
_TTL_LB_POPULARITY_SECONDS = 14 * 86400
_TTL_LB_SIMILAR_SECONDS = 7 * 86400

_LUCENE_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_YEAR_RE = re.compile(r"^(\d{4})")

_PROVENANCE_URL_DOMAINS = (
    "bandcamp.com",
    "discogs.com",
    "wikidata.org",
    "wikipedia.org",
    "allmusic.com",
    "rateyourmusic.com",
    "metal-archives.com",
    "residentadvisor.net",
    "ra.co",
)

_MAX_CACHED_TOP_RECORDINGS = 50


def _parse_year(raw: object) -> int | None:
    if not isinstance(raw, str):
        return None
    match = _YEAR_RE.match(raw.strip())
    if not match:
        return None
    year = int(match.group(1))
    return year if 1500 <= year <= 2100 else None


def _escape_lucene(value: str) -> str:
    return _LUCENE_SPECIAL_RE.sub(r"\\\1", value.strip())


def _fold_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(normalized.split())


class AsyncRateLimiter:
    """Simple async minimum-interval rate limiter (1 req/sec for MusicBrainz)."""

    def __init__(
        self,
        min_interval_seconds: float = 1.05,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._min_interval = max(min_interval_seconds, 0.0)
        self._clock = clock or time.monotonic
        self._last_call: float | None = None
        self._lock: asyncio.Lock | None = None

    async def acquire(self) -> None:
        if self._min_interval <= 0.0:
            return
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            now = self._clock()
            if self._last_call is not None:
                wait = self._min_interval - (now - self._last_call)
                if wait > 0:
                    await asyncio.sleep(wait)
                    now = self._clock()
            self._last_call = now


_SHARED_MB_RATE_LIMITER = AsyncRateLimiter(min_interval_seconds=1.15)


@dataclass(frozen=True)
class ArtistRelation:
    relation_type: str
    target_mbid: str
    target_name: str
    direction: str | None = None


@dataclass(frozen=True)
class ArtistUrlRelation:
    relation_type: str
    url: str


@dataclass(frozen=True)
class ReleaseGroupSummary:
    mbid: str
    title: str
    primary_type: str | None = None
    first_release_date: str | None = None
    first_release_year: int | None = None


@dataclass(frozen=True)
class ArtistSearchHit:
    mbid: str
    name: str
    score: int
    artist_type: str | None = None
    country: str | None = None
    disambiguation: str | None = None
    begin_year: int | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArtistProfile:
    mbid: str
    name: str
    artist_type: str | None = None
    country: str | None = None
    disambiguation: str | None = None
    begin_year: int | None = None
    end_year: int | None = None
    earliest_release_year: int | None = None
    release_groups: tuple[ReleaseGroupSummary, ...] = ()
    tags: tuple[str, ...] = ()
    member_or_related_artists: tuple[ArtistRelation, ...] = ()
    labels: tuple[str, ...] = ()
    urls: tuple[ArtistUrlRelation, ...] = ()

    @property
    def earliest_known_year(self) -> int | None:
        years = [y for y in (self.begin_year, self.earliest_release_year) if y is not None]
        return min(years) if years else None

    @property
    def provenance_urls(self) -> tuple[str, ...]:
        matched: list[str] = []
        for rel in self.urls:
            host = (urlparse(rel.url).hostname or "").lower()
            if any(host == dom or host.endswith(f".{dom}") for dom in _PROVENANCE_URL_DOMAINS):
                matched.append(rel.url)
        return tuple(matched)

    @property
    def max_albums_in_post_2023_year(self) -> int:
        counts: dict[int, int] = {}
        for rg in self.release_groups:
            if rg.first_release_year is None or rg.first_release_year < 2023:
                continue
            if (rg.primary_type or "").lower() in {"album", "ep", ""}:
                counts[rg.first_release_year] = counts.get(rg.first_release_year, 0) + 1
        return max(counts.values(), default=0)


@dataclass(frozen=True)
class RecordingLookupResult:
    artist_mbids: tuple[str, ...]
    artist_credit_name: str | None
    recording_mbid: str | None
    recording_name: str | None
    release_mbid: str | None = None
    release_name: str | None = None


@dataclass(frozen=True)
class TopRecordingResult:
    recording_mbid: str
    recording_name: str
    artist_name: str
    release_name: str | None
    total_listen_count: int
    total_user_count: int


@dataclass(frozen=True)
class SimilarArtistResult:
    artist_mbid: str
    name: str
    score: float
    artist_type: str | None = None
    comment: str | None = None


@dataclass(frozen=True)
class SimilarRecordingResult:
    recording_mbid: str
    recording_name: str
    artist_mbids: tuple[str, ...]
    artist_name: str
    score: float
    release_name: str | None = None


class MusicKnowledgeClient(Protocol):
    """Offline-ready protocol for artist metadata, provenance, and structural hops."""

    async def find_artist(self, name: str) -> ArtistSearchHit | None: ...

    async def get_artist_profile(self, mbid: str) -> ArtistProfile | None: ...

    async def search_artists_by_tags(
        self,
        tags: Sequence[str],
        *,
        country: str | None = None,
        begin_year_from: int | None = None,
        begin_year_to: int | None = None,
        limit: int = 25,
    ) -> list[ArtistSearchHit]: ...


class ListenBrainzDiscoveryClient(Protocol):
    """Protocol for ListenBrainz metadata lookup, popularity, and collaborative filtering."""

    async def lookup_recording(
        self, artist_name: str, recording_name: str
    ) -> RecordingLookupResult | None: ...

    async def get_top_recordings_for_artist(
        self, artist_mbid: str, *, limit: int = 25
    ) -> list[TopRecordingResult]: ...

    async def get_similar_artists(
        self, artist_mbid: str, *, limit: int = 50
    ) -> list[SimilarArtistResult]: ...

    async def get_similar_recordings(
        self, recording_mbid: str, *, limit: int = 50
    ) -> list[SimilarRecordingResult]: ...


def _extract_tags(raw_obj: dict[str, Any]) -> tuple[str, ...]:
    weighted: dict[str, int] = {}
    for field in ("genres", "tags"):
        entries = raw_obj.get(field)
        if not isinstance(entries, list):
            continue
        for item in entries:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip().lower()
            if not name:
                continue
            count = int(item.get("count") or 0)
            # Slightly prioritize official MB genres over freeform tags when tied
            bonus = 1 if field == "genres" else 0
            weighted[name] = max(weighted.get(name, -1000), count + bonus)
    ordered = sorted(weighted.items(), key=lambda kv: (-kv[1], kv[0]))
    return tuple(name for name, score in ordered if score >= 0)[:20]


def _parse_search_hit(raw: dict[str, Any]) -> ArtistSearchHit | None:
    mbid = str(raw.get("id", "")).strip()
    name = str(raw.get("name", "")).strip()
    if not mbid or not name:
        return None
    life_span = raw.get("life-span") if isinstance(raw.get("life-span"), dict) else {}
    return ArtistSearchHit(
        mbid=mbid,
        name=name,
        score=int(raw.get("score") or 0),
        artist_type=str(raw["type"]) if raw.get("type") else None,
        country=str(raw["country"]) if raw.get("country") else None,
        disambiguation=str(raw["disambiguation"]) if raw.get("disambiguation") else None,
        begin_year=_parse_year(life_span.get("begin")),
        tags=_extract_tags(raw),
    )


def _pick_best_artist_hit(
    query_name: str, raw_artists: list[dict[str, Any]]
) -> dict[str, Any] | None:
    target = _fold_name(query_name)
    best_exact: dict[str, Any] | None = None
    best_exact_score = -1

    for raw in raw_artists:
        score = int(raw.get("score") or 0)
        name = _fold_name(str(raw.get("name", "")))
        aliases = [
            _fold_name(str(a.get("name", "")))
            for a in (raw.get("aliases") or [])
            if isinstance(a, dict) and a.get("name")
        ]
        if (name == target or target in aliases) and score >= 70 and score > best_exact_score:
            best_exact = raw
            best_exact_score = score

    if best_exact is not None:
        return best_exact

    if raw_artists:
        top = raw_artists[0]
        if int(top.get("score") or 0) >= 92:
            return top
    return None


def _parse_artist_profile(raw: dict[str, Any]) -> ArtistProfile | None:
    mbid = str(raw.get("id", "")).strip()
    name = str(raw.get("name", "")).strip()
    if not mbid or not name:
        return None

    life_span = raw.get("life-span") if isinstance(raw.get("life-span"), dict) else {}
    begin_year = _parse_year(life_span.get("begin"))
    end_year = _parse_year(life_span.get("end"))

    release_groups: list[ReleaseGroupSummary] = []
    earliest_release_year: int | None = None
    for rg in raw.get("release-groups") or []:
        if not isinstance(rg, dict):
            continue
        rg_id = str(rg.get("id", "")).strip()
        rg_title = str(rg.get("title", "")).strip()
        if not rg_id or not rg_title:
            continue
        first_date = str(rg.get("first-release-date") or "").strip() or None
        first_year = _parse_year(first_date)
        if first_year is not None and (
            earliest_release_year is None or first_year < earliest_release_year
        ):
            earliest_release_year = first_year
        release_groups.append(
            ReleaseGroupSummary(
                mbid=rg_id,
                title=rg_title,
                primary_type=str(rg["primary-type"]) if rg.get("primary-type") else None,
                first_release_date=first_date,
                first_release_year=first_year,
            )
        )

    artist_rels: list[ArtistRelation] = []
    seen_artist_rels: set[tuple[str, str]] = set()
    labels: list[str] = []
    seen_labels: set[str] = set()
    urls: list[ArtistUrlRelation] = []
    seen_urls: set[str] = set()

    for rel in raw.get("relations") or []:
        if not isinstance(rel, dict):
            continue
        target_type = str(rel.get("target-type") or "").strip().lower()
        rel_type = str(rel.get("type") or "").strip().lower()
        if target_type == "artist" and isinstance(rel.get("artist"), dict):
            target = rel["artist"]
            t_mbid = str(target.get("id", "")).strip()
            t_name = str(target.get("name", "")).strip()
            key = (rel_type, t_mbid)
            if t_mbid and t_name and t_mbid != mbid and key not in seen_artist_rels:
                seen_artist_rels.add(key)
                artist_rels.append(
                    ArtistRelation(
                        relation_type=rel_type or "related",
                        target_mbid=t_mbid,
                        target_name=t_name,
                        direction=str(rel["direction"]) if rel.get("direction") else None,
                    )
                )
        elif target_type == "label" and isinstance(rel.get("label"), dict):
            l_name = str(rel["label"].get("name", "")).strip()
            if l_name and l_name.casefold() not in seen_labels:
                seen_labels.add(l_name.casefold())
                labels.append(l_name)
        elif target_type == "url" and isinstance(rel.get("url"), dict):
            resource = str(rel["url"].get("resource", "")).strip()
            if resource and resource not in seen_urls:
                seen_urls.add(resource)
                urls.append(ArtistUrlRelation(relation_type=rel_type or "url", url=resource))

    return ArtistProfile(
        mbid=mbid,
        name=name,
        artist_type=str(raw["type"]) if raw.get("type") else None,
        country=str(raw["country"]) if raw.get("country") else None,
        disambiguation=str(raw["disambiguation"]) if raw.get("disambiguation") else None,
        begin_year=begin_year,
        end_year=end_year,
        earliest_release_year=earliest_release_year,
        release_groups=tuple(release_groups),
        tags=_extract_tags(raw),
        member_or_related_artists=tuple(artist_rels),
        labels=tuple(labels),
        urls=tuple(urls),
    )


class MusicBrainzClient:
    """Rate-limited, SQLite-cached MusicBrainz Web Service v2 client."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        user_agent: str,
        cache: MusicEntityCacheRepository | None = None,
        rate_limiter: AsyncRateLimiter | None = None,
        base_url: str = _MB_BASE_URL,
    ) -> None:
        self._http = http_client
        self._user_agent = user_agent.strip() or "servertools/0.1.0"
        self._cache = cache
        self._rate_limiter = rate_limiter or _SHARED_MB_RATE_LIMITER
        self._base_url = base_url.rstrip("/")

    async def _get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any] | None:
        query = {**params, "fmt": "json"}
        headers = {
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }
        url = f"{self._base_url}/{path.lstrip('/')}"

        max_attempts = 4
        for attempt in range(max_attempts):
            await self._rate_limiter.acquire()
            try:
                response = await self._http.get(url, params=query, headers=headers)
            except httpx.TransportError as exc:
                if attempt < max_attempts - 1:
                    await asyncio.sleep(min(1.2 * (attempt + 1), 4.0))
                    continue
                raise UpstreamError(f"MusicBrainz request failed: {exc}") from exc
            except httpx.HTTPError as exc:
                raise UpstreamError(f"MusicBrainz request failed: {exc}") from exc

            if response.status_code == 404:
                return None

            if response.status_code in {429, 503} and attempt < max_attempts - 1:
                retry_after = response.headers.get("Retry-After")
                default_delay = min(1.2 * (attempt + 1), 4.0)
                try:
                    delay = min(float(retry_after), 5.0) if retry_after else default_delay
                except ValueError:
                    delay = default_delay
                await asyncio.sleep(max(delay, 0.0))
                continue

            if response.status_code >= 400:
                raise UpstreamError(f"MusicBrainz returned HTTP {response.status_code}")

            try:
                data = response.json()
            except ValueError as exc:
                raise UpstreamError("MusicBrainz returned invalid JSON") from exc

            if not isinstance(data, dict):
                raise UpstreamError("MusicBrainz returned unexpected response shape")
            return data

        raise UpstreamError("MusicBrainz rate limit exceeded")

    async def find_artist(self, name: str) -> ArtistSearchHit | None:
        clean = name.strip()
        if not clean:
            return None

        cache_key = normalize_artist_key(clean)
        if self._cache is not None:
            cached = self._cache.get_cached("mb:artist_search", cache_key)
            if cached is not None:
                return (
                    _parse_search_hit(cached.payload) if isinstance(cached.payload, dict) else None
                )

        escaped = _escape_lucene(clean)
        data = await self._get_json("artist", {"query": f'artist:"{escaped}"', "limit": 5})
        raw_artists = [
            item for item in (data.get("artists") if data else []) if isinstance(item, dict)
        ]
        matched = _pick_best_artist_hit(clean, raw_artists)

        if self._cache is not None:
            self._cache.set_cached(
                "mb:artist_search",
                cache_key,
                matched,
                ttl_seconds=_TTL_MB_HIT_SECONDS if matched is not None else _TTL_MB_MISS_SECONDS,
            )

        return _parse_search_hit(matched) if matched is not None else None

    async def get_artist_profile(self, mbid: str) -> ArtistProfile | None:
        clean_mbid = mbid.strip()
        if not clean_mbid:
            return None

        if self._cache is not None:
            cached = self._cache.get_cached("mb:artist_profile", clean_mbid)
            if cached is not None:
                return (
                    _parse_artist_profile(cached.payload)
                    if isinstance(cached.payload, dict)
                    else None
                )

        data = await self._get_json(
            f"artist/{clean_mbid}",
            {"inc": "url-rels+artist-rels+label-rels+release-groups+tags+genres"},
        )

        if self._cache is not None:
            self._cache.set_cached(
                "mb:artist_profile",
                clean_mbid,
                data,
                ttl_seconds=_TTL_MB_PROFILE_SECONDS if data is not None else _TTL_MB_MISS_SECONDS,
            )

        return _parse_artist_profile(data) if data is not None else None

    async def search_artists_by_tags(
        self,
        tags: Sequence[str],
        *,
        country: str | None = None,
        begin_year_from: int | None = None,
        begin_year_to: int | None = None,
        limit: int = 25,
    ) -> list[ArtistSearchHit]:
        clean_tags = sorted({t.strip().lower() for t in tags if t.strip()})
        if not clean_tags:
            return []

        clauses = [f'tag:"{_escape_lucene(t)}"' for t in clean_tags]
        if country and country.strip():
            clauses.append(f"country:{_escape_lucene(country.strip().upper())}")
        if begin_year_from is not None or begin_year_to is not None:
            start = str(begin_year_from) if begin_year_from is not None else "*"
            end = str(begin_year_to) if begin_year_to is not None else "*"
            clauses.append(f"begin:[{start} TO {end}]")

        query = " AND ".join(clauses)
        cache_key = f"{query}|limit={limit}"

        if self._cache is not None:
            cached = self._cache.get_cached("mb:tag_search", cache_key)
            if cached is not None and isinstance(cached.payload, list):
                hits = [
                    _parse_search_hit(item) for item in cached.payload if isinstance(item, dict)
                ]
                return [h for h in hits if h is not None]

        data = await self._get_json("artist", {"query": query, "limit": min(max(limit, 1), 100)})
        raw_artists = [
            item for item in (data.get("artists") if data else []) if isinstance(item, dict)
        ]

        if self._cache is not None:
            self._cache.set_cached(
                "mb:tag_search",
                cache_key,
                raw_artists,
                ttl_seconds=_TTL_MB_TAG_SEARCH_SECONDS,
            )

        hits = [_parse_search_hit(item) for item in raw_artists]
        return [h for h in hits if h is not None]


def _parse_lookup_result(raw: dict[str, Any]) -> RecordingLookupResult | None:
    artist_mbids = tuple(str(m).strip() for m in (raw.get("artist_mbids") or []) if str(m).strip())
    recording_mbid = str(raw.get("recording_mbid") or "").strip() or None
    if not artist_mbids and not recording_mbid:
        return None
    return RecordingLookupResult(
        artist_mbids=artist_mbids,
        artist_credit_name=str(raw["artist_credit_name"])
        if raw.get("artist_credit_name")
        else None,
        recording_mbid=recording_mbid,
        recording_name=str(raw["recording_name"]) if raw.get("recording_name") else None,
        release_mbid=str(raw["release_mbid"]) if raw.get("release_mbid") else None,
        release_name=str(raw["release_name"]) if raw.get("release_name") else None,
    )


def _parse_top_recordings(raw_items: list[Any], *, limit: int) -> list[TopRecordingResult]:
    results: list[TopRecordingResult] = []
    seen_titles: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        rec_mbid = str(item.get("recording_mbid") or "").strip()
        rec_name = str(item.get("recording_name") or "").strip()
        if not rec_mbid or not rec_name:
            continue
        title_key = _fold_name(rec_name)
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)
        artist_name = str(item.get("artist_name") or "").strip()
        if not artist_name and isinstance(item.get("artists"), list):
            names = [
                str(a.get("artist_credit_name") or a.get("name") or "").strip()
                for a in item["artists"]
                if isinstance(a, dict)
            ]
            artist_name = ", ".join(n for n in names if n)
        results.append(
            TopRecordingResult(
                recording_mbid=rec_mbid,
                recording_name=rec_name,
                artist_name=artist_name,
                release_name=str(item["release_name"]) if item.get("release_name") else None,
                total_listen_count=int(item.get("total_listen_count") or 0),
                total_user_count=int(item.get("total_user_count") or 0),
            )
        )
        if len(results) >= limit:
            break
    return results


def _parse_similar_artists(raw_items: list[Any], *, limit: int) -> list[SimilarArtistResult]:
    results: list[SimilarArtistResult] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        mbid = str(item.get("artist_mbid") or "").strip()
        name = str(item.get("name") or "").strip()
        score_raw = item.get("score")
        if not mbid or not name or score_raw is None:
            continue
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            continue
        results.append(
            SimilarArtistResult(
                artist_mbid=mbid,
                name=name,
                score=score,
                artist_type=str(item["type"]) if item.get("type") else None,
                comment=str(item["comment"]) if item.get("comment") else None,
            )
        )
        if len(results) >= limit:
            break
    return results


def _parse_similar_recordings(raw_items: list[Any], *, limit: int) -> list[SimilarRecordingResult]:
    results: list[SimilarRecordingResult] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        rec_mbid = str(item.get("recording_mbid") or "").strip()
        rec_name = str(item.get("recording_name") or "").strip()
        artist_name = str(item.get("artist_credit_name") or item.get("artist_name") or "").strip()
        score_raw = item.get("score")
        if not rec_mbid or not rec_name or not artist_name or score_raw is None:
            continue
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            continue
        artist_mbids = tuple(
            str(m).strip() for m in (item.get("artist_mbids") or []) if str(m).strip()
        )
        results.append(
            SimilarRecordingResult(
                recording_mbid=rec_mbid,
                recording_name=rec_name,
                artist_mbids=artist_mbids,
                artist_name=artist_name,
                score=score,
                release_name=str(item["release_name"]) if item.get("release_name") else None,
            )
        )
        if len(results) >= limit:
            break
    return results


class ListenBrainzClient:
    """SQLite-cached ListenBrainz API + Labs client for MBID lookup, popularity, and similarity."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        user_agent: str,
        base_url: str = "https://api.listenbrainz.org",
        labs_base_url: str = "https://labs.api.listenbrainz.org",
        token: str = "",
        similar_artists_algorithm: str = _DEFAULT_SIMILAR_ARTISTS_ALGO,
        similar_recordings_algorithm: str = _DEFAULT_SIMILAR_RECORDINGS_ALGO,
        cache: MusicEntityCacheRepository | None = None,
    ) -> None:
        self._http = http_client
        self._user_agent = user_agent.strip() or "servertools/0.1.0"
        self._base_url = base_url.rstrip("/")
        self._labs_base_url = labs_base_url.rstrip("/")
        self._token = token.strip()
        self._similar_artists_algo = (
            similar_artists_algorithm.strip() or _DEFAULT_SIMILAR_ARTISTS_ALGO
        )
        self._similar_recordings_algo = (
            similar_recordings_algorithm.strip() or _DEFAULT_SIMILAR_RECORDINGS_ALGO
        )
        self._cache = cache

    def _headers(self, *, include_auth: bool = True) -> dict[str, str]:
        headers = {
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }
        if include_auth and self._token:
            headers["Authorization"] = f"Token {self._token}"
        return headers

    async def lookup_recording(
        self, artist_name: str, recording_name: str
    ) -> RecordingLookupResult | None:
        artist = artist_name.strip()
        recording = recording_name.strip()
        if not artist or not recording:
            return None

        cache_key = f"{normalize_artist_key(artist)}::{normalize_artist_key(recording)}"
        if self._cache is not None:
            cached = self._cache.get_cached("lb:metadata_lookup", cache_key)
            if cached is not None:
                return (
                    _parse_lookup_result(cached.payload)
                    if isinstance(cached.payload, dict)
                    else None
                )

        url = f"{self._base_url}/1/metadata/lookup/"
        try:
            response = await self._http.get(
                url,
                params={"artist_name": artist, "recording_name": recording},
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise UpstreamError(f"ListenBrainz metadata lookup failed: {exc}") from exc

        if response.status_code in {404, 400}:
            data: dict[str, Any] | None = None
        elif response.status_code >= 400:
            raise UpstreamError(
                f"ListenBrainz metadata lookup returned HTTP {response.status_code}"
            )
        else:
            try:
                parsed = response.json()
            except ValueError as exc:
                raise UpstreamError("ListenBrainz returned invalid JSON") from exc
            data = parsed if isinstance(parsed, dict) and parsed else None

        result = _parse_lookup_result(data) if data else None
        if self._cache is not None:
            self._cache.set_cached(
                "lb:metadata_lookup",
                cache_key,
                data if result is not None else None,
                ttl_seconds=_TTL_LB_LOOKUP_SECONDS if result is not None else _TTL_MB_MISS_SECONDS,
            )
        return result

    async def get_top_recordings_for_artist(
        self, artist_mbid: str, *, limit: int = 25
    ) -> list[TopRecordingResult]:
        clean_mbid = artist_mbid.strip()
        if not clean_mbid:
            return []

        if self._cache is not None:
            cached = self._cache.get_cached("lb:top_recordings", clean_mbid)
            if cached is not None and isinstance(cached.payload, list):
                return _parse_top_recordings(cached.payload, limit=limit)

        # Important: omit query params (?count=...) because ListenBrainz requires an auth token
        # when query params are passed on this popularity endpoint; bare path works publicly.
        url = f"{self._base_url}/1/popularity/top-recordings-for-artist/{clean_mbid}"
        try:
            response = await self._http.get(url, headers=self._headers())
        except httpx.HTTPError as exc:
            raise UpstreamError(f"ListenBrainz top recordings request failed: {exc}") from exc

        if response.status_code in {401, 404}:
            logger.info(
                "ListenBrainz top recordings unavailable for %s (HTTP %d)",
                clean_mbid,
                response.status_code,
            )
            return []
        if response.status_code >= 400:
            raise UpstreamError(f"ListenBrainz top recordings returned HTTP {response.status_code}")

        try:
            raw_list = response.json()
        except ValueError as exc:
            raise UpstreamError("ListenBrainz returned invalid JSON") from exc

        if not isinstance(raw_list, list):
            return []

        # Trim to compact top-N entries before caching (raw response can exceed 1 MB)
        compact = [
            {
                "recording_mbid": rec.recording_mbid,
                "recording_name": rec.recording_name,
                "artist_name": rec.artist_name,
                "release_name": rec.release_name,
                "total_listen_count": rec.total_listen_count,
                "total_user_count": rec.total_user_count,
            }
            for rec in _parse_top_recordings(raw_list, limit=_MAX_CACHED_TOP_RECORDINGS)
        ]

        if self._cache is not None:
            self._cache.set_cached(
                "lb:top_recordings",
                clean_mbid,
                compact,
                ttl_seconds=_TTL_LB_POPULARITY_SECONDS if compact else _TTL_MB_MISS_SECONDS,
            )

        return _parse_top_recordings(compact, limit=limit)

    async def get_similar_artists(
        self, artist_mbid: str, *, limit: int = 50
    ) -> list[SimilarArtistResult]:
        clean_mbid = artist_mbid.strip()
        if not clean_mbid:
            return []

        cache_key = f"{clean_mbid}|{self._similar_artists_algo}"
        if self._cache is not None:
            cached = self._cache.get_cached("lb:similar_artists", cache_key)
            if cached is not None and isinstance(cached.payload, list):
                return _parse_similar_artists(cached.payload, limit=limit)

        url = f"{self._labs_base_url}/similar-artists/json"
        try:
            response = await self._http.get(
                url,
                params={
                    "artist_mbids": clean_mbid,
                    "algorithm": self._similar_artists_algo,
                },
                headers=self._headers(include_auth=False),
            )
        except httpx.HTTPError as exc:
            raise UpstreamError(f"ListenBrainz Labs similar-artists failed: {exc}") from exc

        if response.status_code == 404:
            return []
        if response.status_code >= 400:
            raise UpstreamError(
                f"ListenBrainz Labs similar-artists returned HTTP {response.status_code}"
            )

        try:
            raw_list = response.json()
        except ValueError as exc:
            raise UpstreamError("ListenBrainz Labs returned invalid JSON") from exc

        if not isinstance(raw_list, list):
            return []

        # Labs response includes the reference artist itself (with reference_mbid=None); exclude it.
        filtered = [
            item
            for item in raw_list
            if isinstance(item, dict)
            and str(item.get("artist_mbid") or "").strip() != clean_mbid
            and item.get("score") is not None
        ]

        if self._cache is not None:
            self._cache.set_cached(
                "lb:similar_artists",
                cache_key,
                filtered,
                ttl_seconds=_TTL_LB_SIMILAR_SECONDS if filtered else _TTL_MB_MISS_SECONDS,
            )

        return _parse_similar_artists(filtered, limit=limit)

    async def get_similar_recordings(
        self, recording_mbid: str, *, limit: int = 50
    ) -> list[SimilarRecordingResult]:
        clean_mbid = recording_mbid.strip()
        if not clean_mbid:
            return []

        cache_key = f"{clean_mbid}|{self._similar_recordings_algo}"
        if self._cache is not None:
            cached = self._cache.get_cached("lb:similar_recordings", cache_key)
            if cached is not None and isinstance(cached.payload, list):
                return _parse_similar_recordings(cached.payload, limit=limit)

        url = f"{self._labs_base_url}/similar-recordings/json"
        try:
            response = await self._http.get(
                url,
                params={
                    "recording_mbids": clean_mbid,
                    "algorithm": self._similar_recordings_algo,
                },
                headers=self._headers(include_auth=False),
            )
        except httpx.HTTPError as exc:
            raise UpstreamError(f"ListenBrainz Labs similar-recordings failed: {exc}") from exc

        if response.status_code == 404:
            return []
        if response.status_code >= 400:
            raise UpstreamError(
                f"ListenBrainz Labs similar-recordings returned HTTP {response.status_code}"
            )

        try:
            raw_list = response.json()
        except ValueError as exc:
            raise UpstreamError("ListenBrainz Labs returned invalid JSON") from exc

        if not isinstance(raw_list, list):
            return []

        filtered = [
            item
            for item in raw_list
            if isinstance(item, dict)
            and str(item.get("recording_mbid") or "").strip() != clean_mbid
            and item.get("score") is not None
        ]

        if self._cache is not None:
            self._cache.set_cached(
                "lb:similar_recordings",
                cache_key,
                filtered,
                ttl_seconds=_TTL_LB_SIMILAR_SECONDS if filtered else _TTL_MB_MISS_SECONDS,
            )

        return _parse_similar_recordings(filtered, limit=limit)
