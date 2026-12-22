import asyncio
import random
from dataclasses import dataclass, replace
from datetime import date

from servertools.core.exceptions import DomainError, NotFoundError
from servertools.domains.music.client import (
    MusicDiscoveryClient,
    RecentTrack,
    SimilarArtist,
    TrackInfo,
)

DailyCache = dict[tuple[str, date], "MusicRecommendation"]


@dataclass(frozen=True)
class MusicRecommendation:
    artist: str
    artist_url: str | None
    track: TrackInfo | None
    bio: str
    tags: list[str]
    trace: list[str] | None = None
    recommended_date: date | None = None


class MusicRecommendationService:
    """Two-hop match-weighted similar-artist recommender (HTTP-agnostic)."""

    def __init__(
        self,
        client: MusicDiscoveryClient,
        rng: random.Random | None = None,
        daily_cache: DailyCache | None = None,
    ) -> None:
        self._client = client
        self._rng = rng or random.Random()
        self._daily_cache: DailyCache = daily_cache if daily_cache is not None else {}

    def _weighted_sample(
        self, candidates: list[SimilarArtist], *, min_match: float, k: int
    ) -> list[SimilarArtist]:
        pool = [c for c in candidates if c.match >= min_match] or list(candidates)
        picked: list[SimilarArtist] = []
        remaining = list(pool)
        for _ in range(min(k, len(remaining))):
            weights = [max(c.match, 0.01) for c in remaining]
            choice = self._rng.choices(remaining, weights=weights, k=1)[0]
            picked.append(choice)
            remaining.remove(choice)
        return picked

    async def recommend(
        self,
        artist: str,
        *,
        similar_limit: int = 25,
        top_tracks_limit: int = 10,
        min_match: float = 0.25,
        max_hop1_retries: int = 3,
        exclude_artists: set[str] | None = None,
        include_trace: bool = False,
    ) -> MusicRecommendation:
        seed = artist.strip()
        if not seed:
            raise DomainError("Artist name cannot be empty")

        seed_key = seed.casefold()
        excluded_targets = {seed_key} | {a.casefold() for a in (exclude_artists or set())}

        hop1_pool = await self._client.get_similar_artists(seed, limit=similar_limit)
        hop1_candidates = [a for a in hop1_pool if a.name.casefold() != seed_key]
        if not hop1_candidates:
            raise NotFoundError(f"No similar artists found for '{seed}'")

        hop1_tries = self._weighted_sample(
            hop1_candidates, min_match=min_match, k=max_hop1_retries
        )

        chosen_hop1: SimilarArtist | None = None
        chosen_hop2: SimilarArtist | None = None
        for hop1 in hop1_tries:
            hop1_key = hop1.name.casefold()
            hop2_pool = await self._client.get_similar_artists(hop1.name, limit=similar_limit)
            hop2_candidates = [
                a for a in hop2_pool if a.name.casefold() not in (excluded_targets | {hop1_key})
            ]
            if hop2_candidates:
                chosen_hop1 = hop1
                chosen_hop2 = self._weighted_sample(hop2_candidates, min_match=min_match, k=1)[0]
                break

        if chosen_hop1 is None or chosen_hop2 is None:
            raise NotFoundError(f"Could not find a 2-hop recommendation starting from '{seed}'")

        info, top_tracks = await asyncio.gather(
            self._client.get_artist_info(chosen_hop2.name),
            self._client.get_top_tracks(chosen_hop2.name, limit=top_tracks_limit),
        )

        chosen_track = self._rng.choice(top_tracks) if top_tracks else None
        trace = [seed, chosen_hop1.name, info.name] if include_trace else None

        return MusicRecommendation(
            artist=info.name,
            artist_url=info.url or chosen_hop2.url,
            track=chosen_track,
            bio=info.bio,
            tags=info.tags,
            trace=trace,
        )

    async def recommend_daily(
        self,
        username: str,
        *,
        period: str = "3month",
        top_artists_limit: int = 50,
        min_match: float = 0.25,
        max_seed_retries: int = 3,
        include_trace: bool = False,
        refresh: bool = False,
        today: date | None = None,
    ) -> MusicRecommendation:
        user = username.strip()
        if not user:
            raise DomainError("LASTFM_USERNAME is not configured")

        day = today or date.today()
        cache_key = (user.casefold(), day)

        if not refresh and cache_key in self._daily_cache:
            cached = self._daily_cache[cache_key]
            return cached if include_trace else replace(cached, trace=None)

        top_artists = await self._client.get_user_top_artists(
            user, period=period, limit=top_artists_limit
        )
        if not top_artists and period != "overall":
            top_artists = await self._client.get_user_top_artists(
                user, period="overall", limit=top_artists_limit
            )
        if not top_artists:
            raise NotFoundError(f"No listening history found for Last.fm user '{user}'")

        known = set(top_artists)
        seeds = list(top_artists)
        self._rng.shuffle(seeds)

        rec: MusicRecommendation | None = None
        for seed in seeds[:max_seed_retries]:
            try:
                rec = await self.recommend(
                    seed,
                    min_match=min_match,
                    exclude_artists=known,
                    include_trace=True,
                )
                break
            except NotFoundError:
                continue

        if rec is None:
            raise NotFoundError(f"Could not generate daily recommendation for '{user}'")

        daily_rec = replace(rec, recommended_date=day)
        self._daily_cache[cache_key] = daily_rec
        return daily_rec if include_trace else replace(daily_rec, trace=None)

    async def get_user_recent_tracks(
        self, username: str, *, limit: int = 20
    ) -> list[RecentTrack]:
        user = username.strip()
        if not user:
            raise DomainError("Username cannot be empty")
        return await self._client.get_user_recent_tracks(user, limit=limit)
