import asyncio
import json
import logging
import math
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from servertools.core.exceptions import DomainError, NotFoundError, UpstreamError
from servertools.core.llm import LLMClient
from servertools.domains.music.mb_client import (
    ArtistProfile,
    ListenBrainzDiscoveryClient,
    MusicKnowledgeClient,
    TopRecordingResult,
)
from servertools.domains.music.mix_repository import (
    DEFAULT_BUCKET_WEIGHTS,
    ArtistVerdictRepository,
    BridgeStatRecord,
    BucketName,
    MixItemInput,
    MixProfile,
    MixRecord,
    MixStorageRepository,
    default_daily_profile,
    normalize_artist_key,
    normalize_track_key,
)
from servertools.domains.music.repository import ScrobbleRecord, TrackTagRecord
from servertools.domains.music.verifier import ArtistVerificationService
from servertools.domains.music.yt_music import (
    YouTubePlaylistSyncProtocol,
    YouTubeTrackResolverProtocol,
    build_queue_url,
)

logger = logging.getLogger("servertools.music.mix")

_FAVORITE_TAGS = ("liked", "loved")
_SKIP_TAGS = ("skip", "skipped", "disliked")
_AI_SLOP_TAGS = ("ai-slop", "ai_slop")
_NEGATIVE_TAGS = (*_SKIP_TAGS, *_AI_SLOP_TAGS)
_HEAVY_SCROBBLE_ARTIST_THRESHOLD = 5
_PRIMARY_SEED_COOLDOWN_DAYS = 7
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_FALLBACK_GENRE_BRIDGES: dict[str, tuple[str, ...]] = {
    "electronic": ("dub techno", "idm", "krautrock", "trip hop"),
    "big beat": ("breakbeat", "acid house", "industrial rock", "drum and bass"),
    "rock": ("post-punk", "shoegaze", "krautrock", "stoner rock"),
    "alternative rock": ("post-punk", "shoegaze", "trip hop", "noise pop"),
    "indie rock": ("dream pop", "post-punk", "math rock", "chamber pop"),
    "shoegaze": ("dub techno", "krautrock", "dream pop", "post-rock"),
    "metal": ("post-metal", "stoner rock", "industrial", "dark synthwave"),
    "hip hop": ("trip hop", "jazz rap", "dub", "neo-soul"),
    "soundtrack": ("ambient", "modern classical", "post-rock", "dark synthwave"),
    "ambient": ("dub techno", "modern classical", "krautrock", "drone"),
    "pop": ("synth-pop", "dream pop", "nu-disco", "city pop"),
    "jazz": ("nu jazz", "afrobeat", "dub", "ambient"),
    "punk": ("post-punk", "garage rock", "noise rock", "synth-punk"),
}

_DEFAULT_BRIDGE_TAGS = ("post-punk", "dub techno", "trip hop", "krautrock", "shoegaze")
_SHIFT_COUNTRIES = ("JP", "DE", "FR", "SE", "IS", "PL", "BR", "NO", "NL", "AU")

_GENRE_BRIDGE_SYSTEM_PROMPT = (
    "You are a music curator specializing in thoughtful genre discovery.\n"
    "Given a listener's current Seed Cluster (artists + genres) and optional mood context, "
    "propose 4 adjacent-but-genuinely-different MusicBrainz genre/style tags that share sonic "
    "or emotional DNA (rhythm, texture, production, atmosphere) without causing genre whiplash.\n"
    "Use standard lowercase MusicBrainz genre names (e.g., 'dub techno', 'krautrock', "
    "'post-punk', 'trip hop', 'shoegaze', 'afrobeat', 'ambient techno').\n"
    'Respond ONLY with JSON: {"bridges": [{"genre": "...", "why": "short <=80 char bridge"}]}'
)

_SEQUENCER_SYSTEM_PROMPT = (
    "You sequence a curated music mix into a smooth, cohesive listening arc and write brief "
    "liner notes.\n"
    "Rules:\n"
    "- Open with an anchor track when present.\n"
    "- Weave close_orbit and outer_orbit tracks smoothly, easing into bridge_wildcard tracks "
    "without abrupt mood jumps.\n"
    "- ordered_indices MUST contain every integer index from 0 to N-1 exactly once.\n"
    "- title: punchy 3 to 6 word mix title (no quotes, no emojis).\n"
    "- description: 1 to 2 crisp sentences (<= 220 chars) describing the vibe and sonic bridges.\n"
    'Respond ONLY with JSON: {"ordered_indices": [0, ...], "title": "...", "description": "..."}'
)


class ScrobbleHistoryReader(Protocol):
    def list_window(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 1000,
    ) -> list[ScrobbleRecord]: ...

    def get_artist_play_counts(self) -> dict[str, int]: ...

    def get_played_track_keys(self, *, since: datetime | None = None) -> set[tuple[str, str]]: ...


class TrackTagHistoryReader(Protocol):
    def list_tracks_by_tags(
        self, *, tags: Sequence[str], limit: int = 500
    ) -> list[TrackTagRecord]: ...


@dataclass(frozen=True)
class _SeedArtist:
    name: str
    mbid: str
    profile: ArtistProfile
    recording_mbid: str | None = None
    track_name: str | None = None


@dataclass(frozen=True)
class _SelectedTrack:
    artist: str
    track: str
    bucket: BucketName
    artist_mbid: str | None = None
    recording_mbid: str | None = None
    genres: tuple[str, ...] = ()
    bridge_strategy: str | None = None
    bridge_genre: str | None = None
    reason: str | None = None
    trace: tuple[str, ...] = ()


_STRUCTURAL_HOP_RELATIONS = frozenset(
    {
        "member of band",
        "founder",
        "subgroup",
        "is person",
        "supporting musician",
        "vocal supporting musician",
        "instrumental supporting musician",
    }
)

_NOVELTY_TRACK_RE = re.compile(
    r"(?:\b(?:commentary|interview|skit|spoken word|karaoke|instrumental version)\b|"
    r"\((?:live|demo|rehearsal|acoustic demo|radio edit)\b|"
    r"\b4[′']33[″\"]?)",
    re.IGNORECASE,
)


def popularity_damped_score(similarity: float, listen_count: int) -> float:
    """Suppress mega-hub collapse via power-law popularity damping."""
    return float(similarity) / ((1000.0 + max(int(listen_count), 0)) ** 0.45)


def compute_bucket_quotas(
    target_size: int,
    weights: dict[str, float],
    adventurousness: float,
) -> dict[str, int]:
    """Scale bucket shares by adventurousness (0.0 safe .. 1.0 wild) and round to target_size."""
    size = max(1, int(target_size))
    adv = max(0.0, min(1.0, float(adventurousness)))
    delta = (adv - 0.5) * 2.0  # -1.0 .. +1.0

    multipliers = {
        "anchor": max(0.2, 1.0 - 0.50 * delta),
        "close_orbit": max(0.2, 1.0 - 0.25 * delta),
        "outer_orbit": max(0.2, 1.0 + 0.35 * delta),
        "bridge_wildcard": max(0.15, 1.0 + 0.60 * delta),
    }

    scaled = {
        bucket: max(0.0, float(weights.get(bucket, DEFAULT_BUCKET_WEIGHTS[bucket]))) * mult
        for bucket, mult in multipliers.items()
    }
    total = sum(scaled.values())
    if total <= 0:
        scaled = dict(DEFAULT_BUCKET_WEIGHTS)
        total = sum(scaled.values())

    exact = {b: (w / total) * size for b, w in scaled.items()}
    floors = {b: math.floor(val) for b, val in exact.items()}
    remainder = size - sum(floors.values())

    order = sorted(
        exact.keys(),
        key=lambda b: (exact[b] - floors[b], scaled[b]),
        reverse=True,
    )
    for bucket in order[:remainder]:
        floors[bucket] += 1
    return floors


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    cleaned = _CODE_FENCE_RE.sub("", raw.strip()).strip()
    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])
    for text in candidates:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            continue
    return None


def _interleave_buckets(tracks: list[_SelectedTrack]) -> list[_SelectedTrack]:
    """Deterministic arc: open with Anchor -> weave Close/Outer/Wildcard."""
    queues: dict[str, list[_SelectedTrack]] = {
        "anchor": [],
        "close_orbit": [],
        "outer_orbit": [],
        "bridge_wildcard": [],
    }
    for item in tracks:
        queues[item.bucket].append(item)

    pattern: tuple[str, ...] = (
        "anchor",
        "close_orbit",
        "close_orbit",
        "outer_orbit",
        "bridge_wildcard",
    )
    ordered: list[_SelectedTrack] = []
    while any(queues.values()):
        progressed = False
        for bucket in pattern:
            if queues[bucket]:
                ordered.append(queues[bucket].pop(0))
                progressed = True
        if not progressed:
            break
    return ordered


def _matches_tag_filters(
    tags: Sequence[str],
    *,
    exclude_tags: Sequence[str],
) -> bool:
    if not exclude_tags:
        return True
    lowered = {t.strip().lower() for t in tags if t.strip()}
    blocked = {t.strip().lower() for t in exclude_tags if t.strip()}
    return lowered.isdisjoint(blocked)


@dataclass(frozen=True)
class MixQueueUrlResult:
    mix_id: int
    queue_url: str | None
    video_ids: tuple[str, ...]
    resolved_count: int
    total_count: int
    unresolved_tracks: tuple[str, ...]


@dataclass(frozen=True)
class MixYouTubeSyncResult:
    mix_id: int
    playlist_id: str
    playlist_url: str
    yt_music_url: str
    queue_url: str | None
    created_playlist: bool
    tracks_removed: int
    tracks_added: int
    tracks_unresolved: int
    unresolved_tracks: tuple[str, ...]
    synced_at: datetime


@dataclass(frozen=True)
class FeedbackReconcileResult:
    mixes_scanned: int
    items_scanned: int
    items_updated: int
    played_count: int
    loved_count: int
    skipped_count: int
    ai_slop_count: int
    verdicts_flagged_ai_slop: int
    bridge_stats: tuple[BridgeStatRecord, ...]


class DailyMixService:
    """4-bucket scrobble-seeded music discovery engine with Anti-AI-Slop gate and Gemma-4 arc."""

    def __init__(
        self,
        *,
        scrobble_repo: ScrobbleHistoryReader,
        tag_repo: TrackTagHistoryReader,
        mix_repo: MixStorageRepository,
        verdict_repo: ArtistVerdictRepository,
        mb_client: MusicKnowledgeClient,
        lb_client: ListenBrainzDiscoveryClient,
        verifier: ArtistVerificationService,
        llm_client: LLMClient | None = None,
        yt_resolver: YouTubeTrackResolverProtocol | None = None,
        yt_playlist_client: YouTubePlaylistSyncProtocol | None = None,
        default_mix_size: int = 16,
        default_daily_playlist_id: str = "",
        default_playlist_privacy: str = "private",
        rng: random.Random | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._scrobbles = scrobble_repo
        self._tags = tag_repo
        self._mixes = mix_repo
        self._verdicts = verdict_repo
        self._mb = mb_client
        self._lb = lb_client
        self._verifier = verifier
        self._llm = llm_client
        self._yt_resolver = yt_resolver
        self._yt_playlist = yt_playlist_client
        self._default_mix_size = max(1, default_mix_size)
        self._default_daily_playlist_id = default_daily_playlist_id.strip()
        self._default_playlist_privacy = default_playlist_privacy.strip().lower() or "private"
        self._rng = rng or random.Random()
        self._clock = clock or (lambda: datetime.now(UTC))

    # --- Profiles ---

    def get_or_default_profile(self, slug: str = "daily") -> MixProfile:
        clean_slug = slug.strip().lower() or "daily"
        stored = self._mixes.get_profile(clean_slug)
        if stored is not None:
            return stored
        if clean_slug == "daily":
            return self._mixes.upsert_profile(
                default_daily_profile(default_size=self._default_mix_size),
                now=self._clock(),
            )
        raise NotFoundError(f"Mix profile '{clean_slug}' not found")

    def list_profiles(self) -> list[MixProfile]:
        profiles = self._mixes.list_profiles()
        if not any(p.slug == "daily" for p in profiles):
            daily = self._mixes.upsert_profile(
                default_daily_profile(default_size=self._default_mix_size),
                now=self._clock(),
            )
            profiles = sorted([*profiles, daily], key=lambda p: p.slug)
        return profiles

    def upsert_profile(self, profile: MixProfile) -> MixProfile:
        clean_slug = profile.slug.strip().lower()
        if not clean_slug or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", clean_slug):
            raise DomainError(
                "Profile slug must be 1-48 chars of lowercase letters, digits, '-' or '_'"
            )
        if not profile.name.strip():
            raise DomainError("Profile name cannot be empty")
        if not (4 <= profile.target_size <= 50):
            raise DomainError("target_size must be between 4 and 50")
        if not (0.0 <= profile.adventurousness <= 1.0):
            raise DomainError("adventurousness must be between 0.0 and 1.0")
        return self._mixes.upsert_profile(profile, now=self._clock())

    # --- Mix reads & YouTube resolution / sync ---

    def get_latest_mix(self, profile_slug: str = "daily") -> MixRecord:
        clean_slug = profile_slug.strip().lower() or "daily"
        mix = self._mixes.get_latest_mix(clean_slug)
        if mix is None:
            raise NotFoundError(f"No mixes generated yet for profile '{clean_slug}'")
        return mix

    def get_mix(self, mix_id: int) -> MixRecord:
        mix = self._mixes.get_mix(mix_id)
        if mix is None:
            raise NotFoundError(f"Mix #{mix_id} not found")
        return mix

    async def resolve_mix_tracks(self, mix_id: int, *, force_refresh: bool = False) -> MixRecord:
        mix = self.get_mix(mix_id)
        if self._yt_resolver is None:
            raise DomainError("YouTube track resolver is not configured")

        sem = asyncio.Semaphore(3)

        async def resolve_one(
            position: int, artist: str, track: str, current_vid: str | None
        ) -> None:
            if current_vid and not force_refresh:
                return
            async with sem:
                rec = await self._yt_resolver.resolve_track(
                    artist, track, force_refresh=force_refresh
                )
            if rec.video_id:
                self._mixes.update_mix_item_video_id(
                    mix_id=mix.id, position=position, video_id=rec.video_id
                )

        await asyncio.gather(
            *(
                resolve_one(item.position, item.artist, item.track, item.youtube_video_id)
                for item in mix.items
            )
        )
        return self.get_mix(mix.id)

    async def get_mix_queue_url(
        self, mix_id: int, *, force_refresh: bool = False
    ) -> MixQueueUrlResult:
        mix = self.get_mix(mix_id)
        if self._yt_resolver is not None and (
            force_refresh or any(not item.youtube_video_id for item in mix.items)
        ):
            mix = await self.resolve_mix_tracks(mix.id, force_refresh=force_refresh)

        video_ids = tuple(item.youtube_video_id for item in mix.items if item.youtube_video_id)
        unresolved = tuple(
            f"{item.artist} - {item.track}" for item in mix.items if not item.youtube_video_id
        )
        return MixQueueUrlResult(
            mix_id=mix.id,
            queue_url=build_queue_url(video_ids),
            video_ids=video_ids,
            resolved_count=len(video_ids),
            total_count=len(mix.items),
            unresolved_tracks=unresolved,
        )

    async def sync_mix_to_youtube(
        self,
        mix_id: int,
        *,
        playlist_id: str | None = None,
        privacy: str | None = None,
        force_refresh: bool = False,
    ) -> MixYouTubeSyncResult:
        if self._yt_playlist is None:
            raise DomainError("YouTube playlist sync client is not configured")

        queue = await self.get_mix_queue_url(mix_id, force_refresh=force_refresh)
        if not queue.video_ids:
            raise NotFoundError(f"Could not resolve any YouTube Art Tracks for mix #{mix_id}")

        mix = self.get_mix(mix_id)
        profile = self._mixes.get_profile(mix.profile_slug)

        target_playlist_id = (
            (playlist_id.strip() if playlist_id and playlist_id.strip() else None)
            or (profile.youtube_playlist_id if profile else None)
            or mix.youtube_playlist_id
            or (
                self._default_daily_playlist_id
                if mix.profile_slug == "daily" and self._default_daily_playlist_id
                else None
            )
        )

        playlist_title = profile.name if profile else f"Daily Mix ({mix.profile_slug})"
        playlist_description = f"{mix.title} ({mix.mix_date}) — {mix.description}"
        effective_privacy = (privacy or self._default_playlist_privacy).strip().lower()

        sync_res = await self._yt_playlist.sync_rolling_playlist(
            playlist_id=target_playlist_id,
            title=playlist_title,
            description=playlist_description,
            privacy_status=effective_privacy,
            video_ids=queue.video_ids,
        )

        synced_at = self._clock()
        self._mixes.mark_mix_synced(
            mix_id=mix.id,
            youtube_playlist_id=sync_res.playlist_id,
            synced_at=synced_at,
        )
        if profile is not None and profile.youtube_playlist_id != sync_res.playlist_id:
            self._mixes.update_profile_playlist_id(
                profile.slug, sync_res.playlist_id, now=synced_at
            )

        return MixYouTubeSyncResult(
            mix_id=mix.id,
            playlist_id=sync_res.playlist_id,
            playlist_url=sync_res.playlist_url,
            yt_music_url=sync_res.yt_music_url,
            queue_url=queue.queue_url,
            created_playlist=sync_res.created_playlist,
            tracks_removed=sync_res.tracks_removed,
            tracks_added=sync_res.tracks_added,
            tracks_unresolved=len(queue.unresolved_tracks),
            unresolved_tracks=queue.unresolved_tracks,
            synced_at=synced_at,
        )

    def list_bridge_stats(self) -> list[BridgeStatRecord]:
        return self._mixes.list_bridge_stats()

    def reconcile_feedback(
        self,
        *,
        lookback_days: int = 30,
        profile_slug: str | None = None,
        match_window_days: int = 7,
    ) -> FeedbackReconcileResult:
        """Match past mix items against incoming scrobbles & tags to update outcomes/stats."""
        if not (1 <= lookback_days <= 365):
            raise DomainError("lookback_days must be between 1 and 365")
        if not (1 <= match_window_days <= 60):
            raise DomainError("match_window_days must be between 1 and 60")

        now = self._clock()
        since = now - timedelta(days=lookback_days)
        mixes = self._mixes.list_mixes_since(
            since=since,
            profile_slug=profile_slug,
            limit=200,
        )

        if not mixes:
            stats = self._mixes.rebuild_bridge_stats(now=now)
            return FeedbackReconcileResult(
                mixes_scanned=0,
                items_scanned=0,
                items_updated=0,
                played_count=0,
                loved_count=0,
                skipped_count=0,
                ai_slop_count=0,
                verdicts_flagged_ai_slop=0,
                bridge_stats=tuple(stats),
            )

        earliest_mix_at = min(m.created_at for m in mixes)
        scrobbles = self._scrobbles.list_window(since=earliest_mix_at, limit=5000)
        scrobble_times: dict[tuple[str, str], list[datetime]] = {}
        for rec in scrobbles:
            t_key = normalize_track_key(rec.artist, rec.track)
            scrobble_times.setdefault(t_key, []).append(rec.played_at)

        fav_tags = self._tags.list_tracks_by_tags(tags=_FAVORITE_TAGS, limit=1000)
        skip_tags = self._tags.list_tracks_by_tags(tags=_SKIP_TAGS, limit=1000)
        ai_slop_tags = self._tags.list_tracks_by_tags(tags=_AI_SLOP_TAGS, limit=1000)

        fav_times: dict[tuple[str, str], list[datetime]] = {}
        for tag_rec in fav_tags:
            t_key = normalize_track_key(tag_rec.artist, tag_rec.track)
            fav_times.setdefault(t_key, []).append(tag_rec.created_at)

        skip_keys = {normalize_track_key(t.artist, t.track) for t in skip_tags}
        ai_slop_keys = {normalize_track_key(t.artist, t.track) for t in ai_slop_tags}

        # Identify the newest mix ID per profile to know which older mixes have rotated out
        latest_mix_id_by_profile: dict[str, int] = {}
        for mix in mixes:
            prev_id = latest_mix_id_by_profile.get(mix.profile_slug)
            if prev_id is None or mix.id > prev_id:
                latest_mix_id_by_profile[mix.profile_slug] = mix.id

        window_delta = timedelta(days=match_window_days)
        items_scanned = 0
        items_updated = 0
        played_count = 0
        loved_count = 0
        skipped_count = 0
        ai_slop_count = 0
        verdicts_flagged = 0
        flagged_artists: set[str] = set()

        for mix in mixes:
            mix_start = mix.created_at
            mix_end = mix_start + window_delta
            has_rotated = (
                latest_mix_id_by_profile.get(mix.profile_slug) != mix.id
                or now >= mix_end
            )

            for item in mix.items:
                items_scanned += 1
                t_key = normalize_track_key(item.artist, item.track)
                played_in_window = any(
                    mix_start <= ts <= mix_end for ts in scrobble_times.get(t_key, ())
                )
                loved_in_window = any(
                    mix_start <= ts <= mix_end for ts in fav_times.get(t_key, ())
                )
                is_loved_track = t_key in fav_times

                new_outcome: str | None = item.outcome
                if t_key in ai_slop_keys:
                    new_outcome = "ai_slop"
                    a_key = normalize_artist_key(item.artist)
                    if a_key not in flagged_artists:
                        existing_v = self._verdicts.get_verdict(a_key)
                        if existing_v is None or existing_v.verdict != "ai_slop":
                            self._verdicts.upsert_verdict(
                                artist_name=item.artist,
                                mbid=item.artist_mbid,
                                verdict="ai_slop",
                                confidence=1.0,
                                source="manual",
                                signals={"feedback_tag": "ai-slop", "mix_id": mix.id},
                                reason="Tagged ai-slop from mix feedback",
                                updated_at=now,
                            )
                            verdicts_flagged += 1
                        flagged_artists.add(a_key)
                elif t_key in skip_keys:
                    new_outcome = "skipped"
                elif loved_in_window or (played_in_window and is_loved_track):
                    new_outcome = "loved"
                elif played_in_window:
                    if item.outcome != "loved":
                        new_outcome = "played"
                elif has_rotated and item.outcome is None:
                    new_outcome = "skipped"

                if new_outcome is not None and new_outcome != item.outcome:
                    self._mixes.update_mix_item_outcome(
                        mix_id=mix.id,
                        position=item.position,
                        outcome=new_outcome,
                    )
                    items_updated += 1

                if new_outcome == "loved":
                    loved_count += 1
                elif new_outcome == "played":
                    played_count += 1
                elif new_outcome == "skipped":
                    skipped_count += 1
                elif new_outcome == "ai_slop":
                    ai_slop_count += 1

        stats = self._mixes.rebuild_bridge_stats(now=now)
        return FeedbackReconcileResult(
            mixes_scanned=len(mixes),
            items_scanned=items_scanned,
            items_updated=items_updated,
            played_count=played_count,
            loved_count=loved_count,
            skipped_count=skipped_count,
            ai_slop_count=ai_slop_count,
            verdicts_flagged_ai_slop=verdicts_flagged,
            bridge_stats=tuple(stats),
        )

    # --- Main generation pipeline ---

    async def generate_mix(
        self,
        *,
        profile_slug: str = "daily",
        seed_artist: str | None = None,
        tag: str | None = None,
        adventurousness: float | None = None,
        size: int | None = None,
        resolve_youtube: bool = False,
        sync_youtube: bool = False,
    ) -> MixRecord:
        now = self._clock()
        profile = self.get_or_default_profile(profile_slug)

        target_size = size if size is not None else profile.target_size
        if not (4 <= target_size <= 50):
            raise DomainError("size must be between 4 and 50")

        effective_adv = adventurousness if adventurousness is not None else profile.adventurousness
        if not (0.0 <= effective_adv <= 1.0):
            raise DomainError("adventurousness must be between 0.0 and 1.0")

        # Load local listening state & cooldown windows
        play_counts = self._scrobbles.get_artist_play_counts()
        all_played_tracks = self._scrobbles.get_played_track_keys()
        recent_played_tracks_14d = self._scrobbles.get_played_track_keys(
            since=now - timedelta(days=14)
        )
        favorite_records = self._tags.list_tracks_by_tags(tags=_FAVORITE_TAGS, limit=500)
        negative_records = self._tags.list_tracks_by_tags(tags=_NEGATIVE_TAGS, limit=500)

        favorite_track_keys = {normalize_track_key(r.artist, r.track) for r in favorite_records}
        blocked_track_keys = {normalize_track_key(r.artist, r.track) for r in negative_records}
        blocked_ai_artists = {
            v.artist_key for v in self._verdicts.list_verdicts(verdict="ai_slop", limit=500)
        }

        cooldown_since = now - timedelta(days=max(profile.cooldown_days, 1))
        cooldown_artists, cooldown_tracks = self._mixes.list_recent_mix_artists_and_tracks(
            since=cooldown_since
        )
        recent_primary_seeds = self._mixes.list_recent_primary_seed_artists(
            since=now - timedelta(days=_PRIMARY_SEED_COOLDOWN_DAYS)
        )

        # Resolve effective seed mode (query override > profile.seed_source)
        effective_seed_artist = seed_artist.strip() if seed_artist and seed_artist.strip() else None
        effective_tag = tag.strip().lower() if tag and tag.strip() else None
        if not effective_seed_artist and not effective_tag:
            if profile.seed_source.startswith("artist:"):
                effective_seed_artist = profile.seed_source.split(":", 1)[1].strip() or None
            elif profile.seed_source.startswith("tag:"):
                effective_tag = profile.seed_source.split(":", 1)[1].strip().lower() or None

        # Step 1: Cohesive Seed Cluster
        seed_cluster, seed_mode = await self._select_seed_cluster(
            now=now,
            profile=profile,
            seed_artist=effective_seed_artist,
            tag=effective_tag,
            favorite_track_keys=favorite_track_keys,
            blocked_ai_artists=blocked_ai_artists,
            recent_primary_seeds=recent_primary_seeds,
        )
        if not seed_cluster:
            raise NotFoundError(
                "Could not resolve a valid MusicBrainz seed cluster from scrobbles or overrides"
            )

        primary_seed = seed_cluster[0]
        seed_tags = self._collect_seed_tags(seed_cluster, include_tags=profile.include_tags)
        seed_artist_keys = {normalize_artist_key(s.name) for s in seed_cluster}
        seed_mbids = {s.mbid for s in seed_cluster}

        quotas = compute_bucket_quotas(target_size, profile.bucket_weights, effective_adv)
        picked_artists: set[str] = set()
        picked_tracks: set[tuple[str, str]] = set()
        selected: list[_SelectedTrack] = []
        top_recordings_cache: dict[str, list[TopRecordingResult]] = {}

        async def get_top_recs(mbid: str) -> list[TopRecordingResult]:
            if mbid not in top_recordings_cache:
                try:
                    top_recordings_cache[mbid] = await self._lb.get_top_recordings_for_artist(
                        mbid, limit=25
                    )
                except UpstreamError as exc:
                    logger.warning("ListenBrainz top recordings failed for %s: %s", mbid, exc)
                    top_recordings_cache[mbid] = []
            return top_recordings_cache[mbid]

        def can_use_artist(name: str, *, allow_cooldown: bool = False) -> bool:
            key = normalize_artist_key(name)
            if not key or key in picked_artists or key in blocked_ai_artists:
                return False
            if not allow_cooldown and key in cooldown_artists:
                return False
            return True

        def can_use_track(
            artist: str,
            track: str,
            *,
            allow_scrobbled: bool = False,
            allow_cooldown: bool = False,
        ) -> bool:
            t_key = normalize_track_key(artist, track)
            if t_key in picked_tracks or t_key in blocked_track_keys:
                return False
            if not allow_cooldown and t_key in cooldown_tracks:
                return False
            if not allow_scrobbled and t_key in all_played_tracks:
                return False
            return True

        def commit(item: _SelectedTrack) -> None:
            picked_artists.add(normalize_artist_key(item.artist))
            picked_tracks.add(normalize_track_key(item.artist, item.track))
            selected.append(item)

        # Fetch 1-hop ListenBrainz similarity up front (used by Anchors, Close Orbit, Outer Orbit)
        hop1_artist_pool, hop1_recording_pool = await self._fetch_hop1_pools(seed_cluster)
        hop1_mbids = {a.artist_mbid for a, _, _ in hop1_artist_pool}
        hop1_artist_keys = {normalize_artist_key(a.name) for a, _, _ in hop1_artist_pool}

        # Step 2.1 — Bucket 1: Anchors
        anchor_target = quotas["anchor"]
        if anchor_target > 0:
            anchors = await self._build_anchors(
                quota=anchor_target,
                now=now,
                seed_cluster=seed_cluster,
                hop1_artist_keys=hop1_artist_keys,
                favorite_records=favorite_records,
                recent_played_tracks_14d=recent_played_tracks_14d,
                all_played_tracks=all_played_tracks,
                can_use_artist=can_use_artist,
                can_use_track=can_use_track,
                get_top_recs=get_top_recs,
            )
            for item in anchors:
                commit(item)

        # Track leftover verified candidates for spillover backfill if any bucket is short
        overflow_pool: list[_SelectedTrack] = []

        # Step 2.2 — Bucket 2: Close Orbit
        close_target = quotas["close_orbit"]
        close_picked, close_overflow = await self._build_close_orbit(
            quota=close_target,
            seed_cluster=seed_cluster,
            hop1_artist_pool=hop1_artist_pool,
            hop1_recording_pool=hop1_recording_pool,
            seed_artist_keys=seed_artist_keys,
            play_counts=play_counts,
            exclude_tags=profile.exclude_tags,
            can_use_artist=can_use_artist,
            can_use_track=can_use_track,
            get_top_recs=get_top_recs,
        )
        for item in close_picked:
            commit(item)
        overflow_pool.extend(close_overflow)

        # Step 2.3 — Bucket 3: Outer Orbit
        outer_target = quotas["outer_orbit"]
        outer_picked, outer_overflow = await self._build_outer_orbit(
            quota=outer_target,
            seed_cluster=seed_cluster,
            hop1_artist_pool=hop1_artist_pool,
            seed_mbids=seed_mbids,
            hop1_mbids=hop1_mbids,
            play_counts=play_counts,
            exclude_tags=profile.exclude_tags,
            can_use_artist=can_use_artist,
            can_use_track=can_use_track,
            get_top_recs=get_top_recs,
        )
        for item in outer_picked:
            commit(item)
        overflow_pool.extend(outer_overflow)

        # Step 2.4 — Bucket 4: New-Genre Wildcards
        wildcard_target = quotas["bridge_wildcard"]
        wildcards, wildcard_overflow = await self._build_wildcards(
            quota=wildcard_target,
            profile=profile,
            seed_cluster=seed_cluster,
            seed_tags=seed_tags,
            play_counts=play_counts,
            can_use_artist=can_use_artist,
            can_use_track=can_use_track,
            get_top_recs=get_top_recs,
        )
        for item in wildcards:
            commit(item)
        overflow_pool.extend(wildcard_overflow)

        # Spillover backfill if any bucket came up short
        if len(selected) < target_size and overflow_pool:
            for item in overflow_pool:
                if len(selected) >= target_size:
                    break
                if can_use_artist(item.artist) and can_use_track(item.artist, item.track):
                    commit(item)

        if not selected:
            raise NotFoundError("Could not assemble any verified tracks for this mix")

        # Step 4 — Arc Sequencing & Liner Notes (1 Gemma-4 call + deterministic fallback)
        ordered, title, description = await self._sequence_and_annotate(
            tracks=selected,
            profile=profile,
            seed_cluster=seed_cluster,
            seed_tags=seed_tags,
        )

        seed_payload: dict[str, Any] = {
            "mode": seed_mode,
            "primary_artist": primary_seed.name,
            "primary_mbid": primary_seed.mbid,
            "primary_track": primary_seed.track_name,
            "cluster": [
                {"artist": s.name, "mbid": s.mbid, "tags": list(s.profile.tags[:5])}
                for s in seed_cluster
            ],
            "seed_tags": list(seed_tags[:10]),
        }

        mix_items = [
            MixItemInput(
                artist=t.artist,
                track=t.track,
                bucket=t.bucket,
                artist_mbid=t.artist_mbid,
                recording_mbid=t.recording_mbid,
                bridge_strategy=t.bridge_strategy,
                bridge_genre=t.bridge_genre,
                reason=t.reason,
                trace=t.trace,
            )
            for t in ordered
        ]

        saved = self._mixes.save_mix(
            profile_slug=profile.slug,
            mix_date=now.date().isoformat(),
            title=title,
            description=description,
            seed=seed_payload,
            adventurousness=effective_adv,
            items=mix_items,
            youtube_playlist_id=profile.youtube_playlist_id,
            created_at=now,
        )

        if sync_youtube:
            await self.sync_mix_to_youtube(saved.id)
            return self.get_mix(saved.id)
        if resolve_youtube and self._yt_resolver is not None:
            return await self.resolve_mix_tracks(saved.id)
        return saved

    # --- Step 1 helper: Cohesive Seed Cluster ---

    async def _select_seed_cluster(
        self,
        *,
        now: datetime,
        profile: MixProfile,
        seed_artist: str | None,
        tag: str | None,
        favorite_track_keys: set[tuple[str, str]],
        blocked_ai_artists: set[str],
        recent_primary_seeds: set[str],
    ) -> tuple[list[_SeedArtist], str]:
        if seed_artist:
            resolved = await self._resolve_seed_artist(seed_artist)
            return ([resolved] if resolved else []), f"artist:{seed_artist}"

        if tag:
            try:
                hits = await self._mb.search_artists_by_tags([tag], limit=15)
            except UpstreamError as exc:
                logger.warning("MB tag seed search failed for '%s': %s", tag, exc)
                return [], f"tag:{tag}"
            self._rng.shuffle(hits)
            cluster: list[_SeedArtist] = []
            for hit in hits:
                if len(cluster) >= 3:
                    break
                if normalize_artist_key(hit.name) in blocked_ai_artists:
                    continue
                ver = await self._safe_verify_human(hit.name, mbid=hit.mbid)
                if ver is None:
                    continue
                try:
                    prof = await self._mb.get_artist_profile(hit.mbid)
                except UpstreamError as exc:
                    logger.warning("MB profile lookup failed for tag seed %s: %s", hit.name, exc)
                    continue
                if prof is None:
                    continue
                cluster.append(_SeedArtist(name=prof.name, mbid=prof.mbid, profile=prof))
            return cluster, f"tag:{tag}"

        # Default: recent local SQLite scrobbles (+ loved/liked boosts)
        lookback = now - timedelta(days=max(profile.seed_lookback_days, 1))
        recent = self._scrobbles.list_window(since=lookback, limit=500)
        if len(recent) < 5:
            recent = self._scrobbles.list_window(limit=500)

        if not recent:
            raise NotFoundError(
                "No local scrobbles found; pass seed_artist or tag, or scrobble tracks first"
            )

        # Score artists from recent scrobbles (recency decay + favorite boost)
        artist_scores: dict[str, float] = {}
        artist_sample: dict[str, ScrobbleRecord] = {}
        for rec in recent:
            a_key = normalize_artist_key(rec.artist)
            if not a_key or a_key in blocked_ai_artists:
                continue
            age_days = max((now - rec.played_at).total_seconds() / 86400.0, 0.0)
            recency_weight = 1.0 / (1.0 + age_days / 14.0)
            t_key = normalize_track_key(rec.artist, rec.track)
            fav_mult = 2.5 if t_key in favorite_track_keys else 1.0
            artist_scores[a_key] = artist_scores.get(a_key, 0.0) + recency_weight * fav_mult
            # Keep the most recent (or loved) track for metadata lookup
            if a_key not in artist_sample or t_key in favorite_track_keys:
                artist_sample[a_key] = rec

        if not artist_scores:
            raise NotFoundError("No eligible non-blocked artists found in recent scrobbles")

        ranked_keys = sorted(artist_scores.keys(), key=lambda k: artist_scores[k], reverse=True)
        fresh_keys = [k for k in ranked_keys if k not in recent_primary_seeds]
        primary_candidates = fresh_keys or ranked_keys

        # Weighted shuffle among top 12 candidates for daily freshness
        top_pool = primary_candidates[:12]
        ordered_candidates: list[str] = []
        remaining = list(top_pool)
        while remaining:
            weights = [max(artist_scores[k], 0.05) for k in remaining]
            chosen = self._rng.choices(remaining, weights=weights, k=1)[0]
            ordered_candidates.append(chosen)
            remaining.remove(chosen)
        ordered_candidates.extend(primary_candidates[12:20])

        primary: _SeedArtist | None = None
        for a_key in ordered_candidates:
            sample = artist_sample[a_key]
            candidate = await self._resolve_seed_artist(sample.artist, sample.track)
            if candidate is None:
                continue
            ver = await self._safe_verify_human(candidate.name, mbid=candidate.mbid)
            if ver is None:
                continue
            primary = candidate
            break

        if primary is None:
            return [], "recent_scrobbles"

        cluster = [primary]
        primary_tags = set(primary.profile.tags)
        primary_key = normalize_artist_key(primary.name)

        # Pick up to 2 companion seeds from recent scrobbles (prefer tag overlap)
        companions: list[tuple[int, _SeedArtist]] = []
        for a_key in ranked_keys[:10]:
            if a_key == primary_key or len(companions) >= 2:
                continue
            sample = artist_sample[a_key]
            cand = await self._resolve_seed_artist(sample.artist, sample.track)
            if cand is None or cand.mbid == primary.mbid:
                continue
            overlap = len(primary_tags.intersection(cand.profile.tags))
            companions.append((overlap, cand))

        companions.sort(key=lambda pair: pair[0], reverse=True)
        for _, comp in companions[:2]:
            cluster.append(comp)

        return cluster, "recent_scrobbles"

    async def _safe_verify_human(self, artist_name: str, *, mbid: str | None = None) -> Any | None:
        try:
            res = await self._verifier.verify_artist(artist_name, mbid=mbid, fast_mode=True)
        except UpstreamError as exc:
            logger.warning("Skipping %s due to upstream verification error: %s", artist_name, exc)
            return None
        return res if res.verdict.verdict == "human" else None

    async def _resolve_seed_artist(
        self, artist_name: str, track_name: str | None = None
    ) -> _SeedArtist | None:
        artist_mbid: str | None = None
        recording_mbid: str | None = None

        if track_name:
            try:
                lookup = await self._lb.lookup_recording(artist_name, track_name)
                if lookup is not None:
                    artist_mbid = lookup.artist_mbids[0] if lookup.artist_mbids else None
                    recording_mbid = lookup.recording_mbid
            except UpstreamError as exc:
                logger.warning("LB lookup failed for %s - %s: %s", artist_name, track_name, exc)

        if artist_mbid is None:
            try:
                hit = await self._mb.find_artist(artist_name)
                if hit is not None:
                    artist_mbid = hit.mbid
            except UpstreamError as exc:
                logger.warning("MB find_artist failed for %s: %s", artist_name, exc)
                return None

        if artist_mbid is None:
            return None

        try:
            profile = await self._mb.get_artist_profile(artist_mbid)
        except UpstreamError as exc:
            logger.warning("MB profile lookup failed for %s: %s", artist_name, exc)
            return None
        if profile is None:
            return None

        return _SeedArtist(
            name=profile.name,
            mbid=profile.mbid,
            profile=profile,
            recording_mbid=recording_mbid,
            track_name=track_name,
        )

    @staticmethod
    def _collect_seed_tags(
        seed_cluster: Sequence[_SeedArtist], *, include_tags: Sequence[str] = ()
    ) -> list[str]:
        counts: dict[str, int] = {}
        for idx, seed in enumerate(seed_cluster):
            weight = 3 if idx == 0 else 1
            for tag in seed.profile.tags[:8]:
                t = tag.strip().lower()
                if t:
                    counts[t] = counts.get(t, 0) + weight
        for tag in include_tags:
            t = tag.strip().lower()
            if t:
                counts[t] = counts.get(t, 0) + 4
        return [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]

    # --- ListenBrainz 1-hop fetching ---

    async def _fetch_hop1_pools(
        self, seed_cluster: Sequence[_SeedArtist]
    ) -> tuple[list[tuple[Any, str, float]], list[tuple[Any, str]]]:
        sem = asyncio.Semaphore(4)

        async def fetch_sim_artists(seed: _SeedArtist) -> list[tuple[Any, str]]:
            async with sem:
                try:
                    items = await self._lb.get_similar_artists(seed.mbid, limit=65)
                    return [(item, seed.name) for item in items]
                except UpstreamError as exc:
                    logger.warning("LB similar-artists failed for %s: %s", seed.name, exc)
                    return []

        async def fetch_sim_recs(seed: _SeedArtist) -> list[tuple[Any, str]]:
            if not seed.recording_mbid:
                return []
            async with sem:
                try:
                    items = await self._lb.get_similar_recordings(seed.recording_mbid, limit=30)
                    return [(item, seed.name) for item in items]
                except UpstreamError as exc:
                    logger.warning("LB similar-recordings failed for %s: %s", seed.name, exc)
                    return []

        artist_batches, rec_batches = await asyncio.gather(
            asyncio.gather(*(fetch_sim_artists(s) for s in seed_cluster)),
            asyncio.gather(*(fetch_sim_recs(s) for s in seed_cluster)),
        )

        # Deduplicate similar artists, summing scores across cluster seeds
        best_artist: dict[str, tuple[Any, str, float]] = {}
        for batch in artist_batches:
            for item, seed_name in batch:
                prev = best_artist.get(item.artist_mbid)
                if prev is None:
                    best_artist[item.artist_mbid] = (item, seed_name, float(item.score))
                else:
                    best_artist[item.artist_mbid] = (
                        prev[0],
                        prev[1],
                        prev[2] + float(item.score),
                    )

        merged_recs: list[tuple[Any, str]] = []
        for batch in rec_batches:
            merged_recs.extend(batch)
        merged_recs.sort(key=lambda pair: pair[0].score, reverse=True)

        ranked_artists = sorted(best_artist.values(), key=lambda t: t[2], reverse=True)
        return ranked_artists, merged_recs

    # --- Bucket 1: Anchors ---

    async def _build_anchors(
        self,
        *,
        quota: int,
        now: datetime,
        seed_cluster: Sequence[_SeedArtist],
        hop1_artist_keys: set[str],
        favorite_records: Sequence[TrackTagRecord],
        recent_played_tracks_14d: set[tuple[str, str]],
        all_played_tracks: set[tuple[str, str]],
        can_use_artist: Callable[..., bool],
        can_use_track: Callable[..., bool],
        get_top_recs: Callable[[str], Any],
    ) -> list[_SelectedTrack]:
        picked: list[_SelectedTrack] = []
        local_artists: set[str] = set()
        seed_keys = {normalize_artist_key(s.name) for s in seed_cluster}

        # 1a. Rediscovered favorites: loved/liked or older (>30d) scrobbles not played in last 14d
        old_scrobbles = self._scrobbles.list_window(until=now - timedelta(days=30), limit=400)
        anchor_candidates: list[tuple[float, str, str, str]] = []
        seen_keys: set[tuple[str, str]] = set()

        for fav in favorite_records:
            t_key = normalize_track_key(fav.artist, fav.track)
            if t_key in seen_keys or t_key in recent_played_tracks_14d:
                continue
            seen_keys.add(t_key)
            a_key = t_key[0]
            affinity = 2.0 if (a_key in seed_keys or a_key in hop1_artist_keys) else 1.0
            age_bonus = 1.5 if (now - fav.created_at).days >= 30 else 1.0
            anchor_candidates.append(
                (3.0 * affinity * age_bonus, fav.artist, fav.track, "Rediscovered liked track")
            )

        for rec in old_scrobbles:
            t_key = normalize_track_key(rec.artist, rec.track)
            if t_key in seen_keys or t_key in recent_played_tracks_14d:
                continue
            seen_keys.add(t_key)
            a_key = t_key[0]
            affinity = 2.5 if (a_key in seed_keys or a_key in hop1_artist_keys) else 1.0
            anchor_candidates.append(
                (1.5 * affinity, rec.artist, rec.track, "Rediscovered favorite from history")
            )

        # If library is young (<30d), gently relax to loved tracks played >3 days ago
        if len(anchor_candidates) < quota:
            recent_3d = self._scrobbles.get_played_track_keys(since=now - timedelta(days=3))
            for fav in favorite_records:
                t_key = normalize_track_key(fav.artist, fav.track)
                if t_key in seen_keys or t_key in recent_3d:
                    continue
                seen_keys.add(t_key)
                anchor_candidates.append(
                    (1.2, fav.artist, fav.track, "Favorite track from your library")
                )

        anchor_candidates.sort(key=lambda item: item[0], reverse=True)
        for _, artist, track, reason in anchor_candidates:
            if len(picked) >= quota:
                break
            a_key = normalize_artist_key(artist)
            if a_key in local_artists:
                continue
            if not can_use_artist(artist) or not can_use_track(artist, track, allow_scrobbled=True):
                continue
            local_artists.add(a_key)
            picked.append(
                _SelectedTrack(
                    artist=artist,
                    track=track,
                    bucket="anchor",
                    reason=reason,
                    trace=(seed_cluster[0].name, "rediscovered favorite"),
                )
            )

        # 1b. Fallback: unplayed deep cuts from artists in the Seed Cluster
        if len(picked) < quota:
            for seed in seed_cluster:
                if len(picked) >= quota:
                    break
                a_key = normalize_artist_key(seed.name)
                if a_key in local_artists or not can_use_artist(seed.name):
                    continue
                top_recs = await get_top_recs(seed.mbid)
                for rec in top_recs:
                    t_key = normalize_track_key(seed.name, rec.recording_name)
                    if t_key in all_played_tracks:
                        continue
                    if not can_use_track(seed.name, rec.recording_name):
                        continue
                    local_artists.add(a_key)
                    picked.append(
                        _SelectedTrack(
                            artist=seed.name,
                            track=rec.recording_name,
                            bucket="anchor",
                            artist_mbid=seed.mbid,
                            recording_mbid=rec.recording_mbid,
                            genres=seed.profile.tags[:5],
                            reason=f"Unplayed deep cut from seed artist {seed.name}",
                            trace=(seed.name, "deep cut"),
                        )
                    )
                    break

        return picked

    # --- Bucket 2: Close Orbit ---

    async def _build_close_orbit(
        self,
        *,
        quota: int,
        seed_cluster: Sequence[_SeedArtist],
        hop1_artist_pool: Sequence[tuple[Any, str, float]],
        hop1_recording_pool: Sequence[tuple[Any, str]],
        seed_artist_keys: set[str],
        play_counts: dict[str, int],
        exclude_tags: Sequence[str],
        can_use_artist: Callable[..., bool],
        can_use_track: Callable[..., bool],
        get_top_recs: Callable[[str], Any],
    ) -> tuple[list[_SelectedTrack], list[_SelectedTrack]]:
        picked: list[_SelectedTrack] = []
        overflow: list[_SelectedTrack] = []
        local_artists: set[str] = set()
        want_total = quota + 3

        # 2a. Recording-level 1-hop similar tracks (up to ~half the bucket)
        rec_limit = max(1, quota // 2) if quota > 0 else 0
        for rec, seed_name in hop1_recording_pool[:20]:
            if len(picked) >= rec_limit:
                break
            a_key = normalize_artist_key(rec.artist_name)
            if (
                a_key in seed_artist_keys
                or a_key in local_artists
                or play_counts.get(a_key, 0) > _HEAVY_SCROBBLE_ARTIST_THRESHOLD
            ):
                continue
            if not can_use_artist(rec.artist_name) or not can_use_track(
                rec.artist_name, rec.recording_name
            ):
                continue

            cand_mbid = rec.artist_mbids[0] if rec.artist_mbids else None
            ver = await self._safe_verify_human(rec.artist_name, mbid=cand_mbid)
            if ver is None:
                continue
            cand_tags = tuple(ver.verdict.signals.get("tags") or ())
            if not _matches_tag_filters(cand_tags, exclude_tags=exclude_tags):
                continue

            local_artists.add(a_key)
            picked.append(
                _SelectedTrack(
                    artist=ver.verdict.artist_name,
                    track=rec.recording_name,
                    bucket="close_orbit",
                    artist_mbid=ver.verdict.mbid or cand_mbid,
                    recording_mbid=rec.recording_mbid,
                    genres=cand_tags[:5],
                    reason=f"Track-level ListenBrainz match from {seed_name}",
                    trace=(seed_name, f"similar track: {ver.verdict.artist_name}"),
                )
            )

        # 2b. Artist-level 1-hop similar artists with popularity damping
        eligible = [
            (art, seed_name, raw_score)
            for art, seed_name, raw_score in hop1_artist_pool
            if normalize_artist_key(art.name) not in seed_artist_keys
            and normalize_artist_key(art.name) not in local_artists
            and play_counts.get(normalize_artist_key(art.name), 0)
            <= _HEAVY_SCROBBLE_ARTIST_THRESHOLD
            and can_use_artist(art.name)
        ][:45]

        sem = asyncio.Semaphore(4)

        async def score_with_damping(
            art: Any, seed_name: str, raw_score: float
        ) -> tuple[float, Any, str, list[TopRecordingResult]]:
            async with sem:
                top_recs = await get_top_recs(art.artist_mbid)
            total_listens = sum(r.total_listen_count for r in top_recs[:10])
            damped = popularity_damped_score(raw_score, total_listens)
            jitter = self._rng.uniform(0.92, 1.08)
            return damped * jitter, art, seed_name, top_recs

        scored = await asyncio.gather(
            *(score_with_damping(art, seed_name, score) for art, seed_name, score in eligible)
        )
        scored.sort(key=lambda item: item[0], reverse=True)

        for _, art, seed_name, top_recs in scored:
            if len(picked) + len(overflow) >= want_total:
                break
            a_key = normalize_artist_key(art.name)
            if a_key in local_artists:
                continue

            ver = await self._safe_verify_human(art.name, mbid=art.artist_mbid)
            if ver is None:
                continue
            cand_tags = tuple(ver.verdict.signals.get("tags") or ())
            if not _matches_tag_filters(cand_tags, exclude_tags=exclude_tags):
                continue

            chosen = self._pick_unplayed_track(
                artist=ver.verdict.artist_name,
                mbid=ver.verdict.mbid or art.artist_mbid,
                top_recs=top_recs,
                can_use_track=can_use_track,
            )
            if chosen is None:
                continue
            track_name, rec_mbid = chosen
            local_artists.add(a_key)
            item = _SelectedTrack(
                artist=ver.verdict.artist_name,
                track=track_name,
                bucket="close_orbit",
                artist_mbid=ver.verdict.mbid or art.artist_mbid,
                recording_mbid=rec_mbid,
                genres=cand_tags[:5],
                reason=f"Close ListenBrainz neighbor to {seed_name}",
                trace=(seed_name, ver.verdict.artist_name),
            )
            if len(picked) < quota:
                picked.append(item)
            else:
                overflow.append(item)

        return picked, overflow

    # --- Bucket 3: Outer Orbit ---

    async def _build_outer_orbit(
        self,
        *,
        quota: int,
        seed_cluster: Sequence[_SeedArtist],
        hop1_artist_pool: Sequence[tuple[Any, str, float]],
        seed_mbids: set[str],
        hop1_mbids: set[str],
        play_counts: dict[str, int],
        exclude_tags: Sequence[str],
        can_use_artist: Callable[..., bool],
        can_use_track: Callable[..., bool],
        get_top_recs: Callable[[str], Any],
    ) -> tuple[list[_SelectedTrack], list[_SelectedTrack]]:
        picked: list[_SelectedTrack] = []
        overflow: list[_SelectedTrack] = []
        local_artists: set[str] = set()
        want_total = quota + 3

        # 3a. MusicBrainz structural hops (band members, side projects, subgroups)
        structural_candidates: list[tuple[str, str, tuple[str, ...]]] = []
        for seed in seed_cluster:
            for rel in seed.profile.member_or_related_artists:
                if rel.target_mbid in seed_mbids:
                    continue
                if rel.relation_type.strip().lower() not in _STRUCTURAL_HOP_RELATIONS:
                    continue
                structural_candidates.append(
                    (
                        rel.target_mbid,
                        rel.target_name,
                        (seed.name, f"{rel.relation_type}: {rel.target_name}"),
                    )
                )
        self._rng.shuffle(structural_candidates)

        # Reserve up to ~half of outer_orbit for structural hops, rest for 2-hop LB walk
        structural_cap = max(1, quota // 2) if quota > 0 else 0
        for cand_mbid, cand_name, trace in structural_candidates[:8]:
            if len(picked) >= structural_cap:
                break
            a_key = normalize_artist_key(cand_name)
            if (
                a_key in local_artists
                or play_counts.get(a_key, 0) > _HEAVY_SCROBBLE_ARTIST_THRESHOLD
                or not can_use_artist(cand_name)
            ):
                continue

            ver = await self._safe_verify_human(cand_name, mbid=cand_mbid)
            if ver is None:
                continue
            cand_tags = tuple(ver.verdict.signals.get("tags") or ())
            if not _matches_tag_filters(cand_tags, exclude_tags=exclude_tags):
                continue

            top_recs = await get_top_recs(cand_mbid)
            chosen = self._pick_unplayed_track(
                artist=ver.verdict.artist_name,
                mbid=cand_mbid,
                top_recs=top_recs,
                can_use_track=can_use_track,
            )
            if chosen is None:
                continue
            track_name, rec_mbid = chosen
            local_artists.add(a_key)
            picked.append(
                _SelectedTrack(
                    artist=ver.verdict.artist_name,
                    track=track_name,
                    bucket="outer_orbit",
                    artist_mbid=cand_mbid,
                    recording_mbid=rec_mbid,
                    genres=cand_tags[:5],
                    reason=f"MusicBrainz structural link ({trace[1]})",
                    trace=(*trace, ver.verdict.artist_name)
                    if trace[-1] != ver.verdict.artist_name
                    else trace,
                )
            )

        # 3b. 2-hop ListenBrainz walk (exclude hop-0 and hop-1 artists, popularity damped)
        # Pick 3 distinct mid-rank hop-1 stepping stones (ranks 6..28) to avoid mega-hubs
        stepping_pool = list(
            hop1_artist_pool[6:28] or hop1_artist_pool[1:14] or hop1_artist_pool[:4]
        )
        self._rng.shuffle(stepping_pool)
        stepping_stones = stepping_pool[:3]

        sem = asyncio.Semaphore(4)

        async def fetch_hop2(hop1_art: Any, seed_name: str) -> list[tuple[Any, str, str]]:
            async with sem:
                try:
                    items = await self._lb.get_similar_artists(hop1_art.artist_mbid, limit=45)
                    return [(item, seed_name, hop1_art.name) for item in items]
                except UpstreamError as exc:
                    logger.warning("LB hop-2 failed for %s: %s", hop1_art.name, exc)
                    return []

        hop2_batches = await asyncio.gather(
            *(fetch_hop2(art, seed_name) for art, seed_name, _ in stepping_stones)
        )

        hop2_dedup: dict[str, tuple[Any, str, str, float]] = {}
        excluded_mbids = seed_mbids | hop1_mbids
        for batch in hop2_batches:
            for item, seed_name, hop1_name in batch:
                if item.artist_mbid in excluded_mbids:
                    continue
                a_key = normalize_artist_key(item.name)
                if (
                    a_key in local_artists
                    or play_counts.get(a_key, 0) > _HEAVY_SCROBBLE_ARTIST_THRESHOLD
                    or not can_use_artist(item.name)
                ):
                    continue
                prev = hop2_dedup.get(item.artist_mbid)
                if prev is None or item.score > prev[3]:
                    hop2_dedup[item.artist_mbid] = (item, seed_name, hop1_name, float(item.score))

        hop2_shortlist = sorted(hop2_dedup.values(), key=lambda t: t[3], reverse=True)[:32]

        async def damp_hop2(
            item: Any, seed_name: str, hop1_name: str, raw_score: float
        ) -> tuple[float, Any, str, str, list[TopRecordingResult]]:
            async with sem:
                top_recs = await get_top_recs(item.artist_mbid)
            total_listens = sum(r.total_listen_count for r in top_recs[:10])
            damped = popularity_damped_score(raw_score, total_listens)
            return damped * self._rng.uniform(0.9, 1.1), item, seed_name, hop1_name, top_recs

        hop2_scored = await asyncio.gather(
            *(damp_hop2(it, sn, h1, sc) for it, sn, h1, sc in hop2_shortlist)
        )
        hop2_scored.sort(key=lambda t: t[0], reverse=True)

        for _, art, seed_name, hop1_name, top_recs in hop2_scored:
            if len(picked) + len(overflow) >= want_total:
                break
            a_key = normalize_artist_key(art.name)
            if a_key in local_artists:
                continue

            ver = await self._safe_verify_human(art.name, mbid=art.artist_mbid)
            if ver is None:
                continue
            cand_tags = tuple(ver.verdict.signals.get("tags") or ())
            if not _matches_tag_filters(cand_tags, exclude_tags=exclude_tags):
                continue

            chosen = self._pick_unplayed_track(
                artist=ver.verdict.artist_name,
                mbid=ver.verdict.mbid or art.artist_mbid,
                top_recs=top_recs,
                can_use_track=can_use_track,
            )
            if chosen is None:
                continue
            track_name, rec_mbid = chosen
            local_artists.add(a_key)
            item = _SelectedTrack(
                artist=ver.verdict.artist_name,
                track=track_name,
                bucket="outer_orbit",
                artist_mbid=ver.verdict.mbid or art.artist_mbid,
                recording_mbid=rec_mbid,
                genres=cand_tags[:5],
                reason=f"2-hop discovery via {hop1_name}",
                trace=(seed_name, hop1_name, ver.verdict.artist_name),
            )
            if len(picked) < quota:
                picked.append(item)
            else:
                overflow.append(item)

        return picked, overflow

    # --- Bucket 4: New-Genre Wildcards ---

    async def _build_wildcards(
        self,
        *,
        quota: int,
        profile: MixProfile,
        seed_cluster: Sequence[_SeedArtist],
        seed_tags: Sequence[str],
        play_counts: dict[str, int],
        can_use_artist: Callable[..., bool],
        can_use_track: Callable[..., bool],
        get_top_recs: Callable[[str], Any],
    ) -> tuple[list[_SelectedTrack], list[_SelectedTrack]]:
        if quota <= 0:
            return [], []

        picked: list[_SelectedTrack] = []
        overflow: list[_SelectedTrack] = []
        local_artists: set[str] = set()
        want_total = quota + 2

        # Read bridge feedback stats so skipped bridges cool down and loved ones get boosted
        bridge_scores: dict[tuple[str, str], float] = {}
        cooled_bridges: set[tuple[str, str]] = set()
        for stat in self._mixes.list_bridge_stats():
            key = (stat.bridge_strategy, stat.bridge_genre.lower())
            bridge_scores[key] = (
                stat.loved_count * 2.5 + stat.played_count * 1.0 - stat.skipped_count * 1.5
            )
            if stat.skipped_count >= 2 and stat.played_count == 0 and stat.loved_count == 0:
                cooled_bridges.add(key)

        # Build candidate bridge queries rotating across Strategies A, B, and C
        bridge_plans: list[dict[str, Any]] = []

        # Strategy A — Sonic-DNA Genre Bridge (1 Gemma-4 call + deterministic fallback)
        sonic_bridges = await self._propose_sonic_dna_bridges(
            seed_cluster=seed_cluster,
            seed_tags=seed_tags,
            context_prompt=profile.context_prompt,
            exclude_tags=profile.exclude_tags,
        )
        for genre, why in sonic_bridges:
            bridge_plans.append(
                {
                    "strategy": "sonic_dna_bridge",
                    "genre": genre,
                    "tags": [genre],
                    "country": None,
                    "year_from": None,
                    "year_to": None,
                    "why": why,
                }
            )

        # Strategy B — Cross-Pollination Bridge (2 distinct genres from user taste)
        distinct_tags = [t for t in seed_tags if t not in {e.lower() for e in profile.exclude_tags}]
        if len(distinct_tags) >= 2:
            t1, t2 = distinct_tags[0], distinct_tags[1]
            bridge_plans.append(
                {
                    "strategy": "cross_pollination",
                    "genre": f"{t1} + {t2}",
                    "tags": [t1, t2],
                    "country": None,
                    "year_from": None,
                    "year_to": None,
                    "why": f"Cross-pollinating {t1} and {t2}",
                }
            )

        # Strategy C — Era / Geography Shift
        anchor_tag = distinct_tags[0] if distinct_tags else "electronic"
        seed_country = (seed_cluster[0].profile.country or "").upper()
        shift_countries = [c for c in _SHIFT_COUNTRIES if c != seed_country]
        chosen_country = self._rng.choice(shift_countries) if shift_countries else "DE"
        seed_year = seed_cluster[0].profile.earliest_known_year or 2010
        year_from, year_to = (1970, 1995) if seed_year >= 2000 else (2005, 2022)
        bridge_plans.append(
            {
                "strategy": "era_geo_shift",
                "genre": f"{anchor_tag} ({chosen_country}, {year_from}-{year_to})",
                "tags": [anchor_tag],
                "country": chosen_country,
                "year_from": year_from,
                "year_to": year_to,
                "why": (
                    f"Era/geography shift: {anchor_tag} from {chosen_country} "
                    f"({year_from}-{year_to})"
                ),
            }
        )

        # Sort plans favoring loved/played bridges, keeping A/B/C variety and cooling down duds
        def plan_priority(plan: dict[str, Any]) -> tuple[int, int, float]:
            key = (plan["strategy"], plan["genre"].lower())
            cooldown_rank = 1 if key in cooled_bridges else 0
            strategy_rank = {
                "sonic_dna_bridge": 0,
                "cross_pollination": 1,
                "era_geo_shift": 2,
            }.get(plan["strategy"], 3)
            feedback = bridge_scores.get(key, 0.0)
            return (cooldown_rank, strategy_rank, -feedback)

        # Try active (non-cooled) A/B/C strategies first, then cooled bridges only as last resort
        ordered_plans: list[dict[str, Any]] = []
        active_by_strat: dict[str, list[dict[str, Any]]] = {
            "sonic_dna_bridge": [],
            "cross_pollination": [],
            "era_geo_shift": [],
        }
        cooled_plans: list[dict[str, Any]] = []
        for plan in sorted(bridge_plans, key=plan_priority):
            key = (plan["strategy"], plan["genre"].lower())
            if key in cooled_bridges:
                cooled_plans.append(plan)
            else:
                active_by_strat.setdefault(plan["strategy"], []).append(plan)
        while any(active_by_strat.values()):
            for strat in ("sonic_dna_bridge", "cross_pollination", "era_geo_shift"):
                if active_by_strat[strat]:
                    ordered_plans.append(active_by_strat[strat].pop(0))
        ordered_plans.extend(cooled_plans)

        for plan in ordered_plans:
            if len(picked) + len(overflow) >= want_total:
                break
            try:
                hits = await self._mb.search_artists_by_tags(
                    plan["tags"],
                    country=plan["country"],
                    begin_year_from=plan["year_from"],
                    begin_year_to=plan["year_to"],
                    limit=15,
                )
                # If era+geo filter was too narrow, relax year filter keeping country shift
                if not hits and plan["strategy"] == "era_geo_shift" and plan["country"]:
                    hits = await self._mb.search_artists_by_tags(
                        plan["tags"], country=plan["country"], limit=15
                    )
            except UpstreamError as exc:
                logger.warning(
                    "Wildcard MB tag search failed for %s (%s): %s",
                    plan["strategy"],
                    plan["genre"],
                    exc,
                )
                continue
            if not hits:
                continue

            self._rng.shuffle(hits)
            for hit in hits[:6]:
                a_key = normalize_artist_key(hit.name)
                if (
                    a_key in local_artists
                    or play_counts.get(a_key, 0) > _HEAVY_SCROBBLE_ARTIST_THRESHOLD
                    or not can_use_artist(hit.name)
                ):
                    continue

                ver = await self._safe_verify_human(hit.name, mbid=hit.mbid)
                if ver is None:
                    continue
                cand_tags = tuple(ver.verdict.signals.get("tags") or ())
                if not _matches_tag_filters(cand_tags, exclude_tags=profile.exclude_tags):
                    continue

                top_recs = await get_top_recs(hit.mbid)
                chosen = self._pick_unplayed_track(
                    artist=ver.verdict.artist_name,
                    mbid=hit.mbid,
                    top_recs=top_recs,
                    can_use_track=can_use_track,
                )
                if chosen is None:
                    continue
                track_name, rec_mbid = chosen
                local_artists.add(a_key)
                item = _SelectedTrack(
                    artist=ver.verdict.artist_name,
                    track=track_name,
                    bucket="bridge_wildcard",
                    artist_mbid=hit.mbid,
                    recording_mbid=rec_mbid,
                    genres=cand_tags[:5],
                    bridge_strategy=plan["strategy"],
                    bridge_genre=plan["genre"],
                    reason=plan["why"],
                    trace=(
                        seed_cluster[0].name,
                        f"{plan['strategy']}: {plan['genre']}",
                        ver.verdict.artist_name,
                    ),
                )
                if len(picked) < quota:
                    picked.append(item)
                else:
                    overflow.append(item)
                break  # 1 track per bridge plan to maximize genre diversity

        return picked, overflow

    async def _propose_sonic_dna_bridges(
        self,
        *,
        seed_cluster: Sequence[_SeedArtist],
        seed_tags: Sequence[str],
        context_prompt: str | None,
        exclude_tags: Sequence[str],
    ) -> list[tuple[str, str]]:
        existing = {t.lower() for t in seed_tags}
        blocked = {t.lower() for t in exclude_tags}

        if self._llm is not None:
            payload: dict[str, Any] = {
                "seed_artists": [s.name for s in seed_cluster],
                "seed_genres": list(seed_tags[:8]),
                "context": context_prompt,
                "exclude_genres": list(blocked),
            }
            try:
                raw = await self._llm.complete(
                    system=_GENRE_BRIDGE_SYSTEM_PROMPT,
                    user=json.dumps(payload, ensure_ascii=False),
                    max_tokens=240,
                    temperature=0.4,
                )
                parsed = _extract_json_object(raw)
                bridges_raw = parsed.get("bridges") if isinstance(parsed, dict) else None
                if isinstance(bridges_raw, list):
                    results: list[tuple[str, str]] = []
                    seen: set[str] = set()
                    for entry in bridges_raw:
                        if not isinstance(entry, dict):
                            continue
                        genre = str(entry.get("genre") or "").strip().lower()
                        why = str(entry.get("why") or "").strip()[:120]
                        if not genre or genre in blocked or genre in seen:
                            continue
                        seen.add(genre)
                        results.append((genre, why or f"Sonic-DNA genre bridge into {genre}"))
                    if results:
                        return results[:4]
            except UpstreamError as exc:
                logger.warning("Gemma genre-bridge call failed, using fallback: %s", exc.message)

        # Deterministic sonic-adjacency fallback
        fallback: list[tuple[str, str]] = []
        seen_fb: set[str] = set()
        for seed_tag in seed_tags:
            for candidate in _FALLBACK_GENRE_BRIDGES.get(seed_tag.lower(), ()):
                if candidate in existing or candidate in blocked or candidate in seen_fb:
                    continue
                seen_fb.add(candidate)
                fallback.append((candidate, f"Sonic-DNA bridge from {seed_tag} to {candidate}"))
        for candidate in _DEFAULT_BRIDGE_TAGS:
            if candidate in blocked or candidate in seen_fb:
                continue
            seen_fb.add(candidate)
            fallback.append((candidate, f"Adjacent genre bridge into {candidate}"))
        return fallback[:4]

    # --- Track selection helper ---

    def _pick_unplayed_track(
        self,
        *,
        artist: str,
        mbid: str,
        top_recs: Sequence[TopRecordingResult],
        can_use_track: Callable[..., bool],
    ) -> tuple[str, str | None] | None:
        eligible: list[TopRecordingResult] = [
            rec
            for rec in top_recs[:20]
            if can_use_track(artist, rec.recording_name)
            and not _NOVELTY_TRACK_RE.search(rec.recording_name)
        ]
        if not eligible:
            return None
        # For big catalogs with many well-listened tracks, skip the #1 overplayed radio single
        # and sample from ranks #2..#10 so orbit picks feel fresh rather than generic top-40 hits.
        if len(eligible) >= 8 and eligible[7].total_user_count >= 25:
            pool = eligible[1:10]
        elif len(eligible) >= 5 and eligible[4].total_user_count >= 50:
            pool = eligible[1:6]
        else:
            pool = eligible[:4]
        chosen = self._rng.choice(pool)
        return chosen.recording_name, chosen.recording_mbid

    # --- Step 4: Arc Sequencing & Liner Notes ---

    async def _sequence_and_annotate(
        self,
        *,
        tracks: list[_SelectedTrack],
        profile: MixProfile,
        seed_cluster: Sequence[_SeedArtist],
        seed_tags: Sequence[str],
    ) -> tuple[list[_SelectedTrack], str, str]:
        if self._llm is not None and len(tracks) >= 2:
            items_payload = [
                {
                    "index": idx,
                    "artist": t.artist,
                    "track": t.track,
                    "bucket": t.bucket,
                    "genres": list(t.genres[:4]),
                    "bridge_genre": t.bridge_genre,
                }
                for idx, t in enumerate(tracks)
            ]
            user_payload = {
                "profile_name": profile.name,
                "context_prompt": profile.context_prompt,
                "seed_artists": [s.name for s in seed_cluster],
                "tracks": items_payload,
            }
            try:
                raw = await self._llm.complete(
                    system=_SEQUENCER_SYSTEM_PROMPT,
                    user=json.dumps(user_payload, ensure_ascii=False),
                    max_tokens=320,
                    temperature=0.35,
                )
                parsed = _extract_json_object(raw)
                if isinstance(parsed, dict):
                    raw_indices = parsed.get("ordered_indices")
                    title = str(parsed.get("title") or "").strip().strip("\"'")[:80]
                    desc = str(parsed.get("description") or "").strip()[:280]
                    if (
                        isinstance(raw_indices, list)
                        and len(raw_indices) == len(tracks)
                        and all(isinstance(i, int) for i in raw_indices)
                        and sorted(raw_indices) == list(range(len(tracks)))
                        and title
                        and desc
                    ):
                        ordered = [tracks[i] for i in raw_indices]
                        return ordered, title, desc
                logger.warning("Gemma sequencer returned invalid structure, using fallback")
            except UpstreamError as exc:
                logger.warning("Gemma sequencer failed, using deterministic fallback: %s", exc)

        ordered = _interleave_buckets(tracks)
        primary_name = seed_cluster[0].name
        bridges = [t.bridge_genre for t in ordered if t.bridge_genre]
        bridge_text = f" branching into {', '.join(dict.fromkeys(bridges[:2]))}" if bridges else ""
        title = f"{profile.name.split('(')[0].strip()}: {primary_name} Orbit"
        description = (
            f"Seeded from {primary_name}"
            + (f" ({', '.join(seed_tags[:2])})" if seed_tags else "")
            + f", balancing familiar anchors with human-verified discoveries{bridge_text}."
        )
        return ordered, title, description
