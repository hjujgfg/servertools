import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from servertools.core.exceptions import DomainError, UpstreamError
from servertools.core.llm import LLMClient
from servertools.domains.music.mb_client import (
    ArtistProfile,
    ListenBrainzDiscoveryClient,
    MusicKnowledgeClient,
)
from servertools.domains.music.mix_repository import (
    ArtistVerdictRecord,
    ArtistVerdictRepository,
    VerdictValue,
    normalize_artist_key,
)

logger = logging.getLogger("servertools.music.verifier")

_PRE_AI_ERA_CUTOFF_YEAR = 2023
_HIGH_VELOCITY_ALBUMS_PER_YEAR = 5
_LB_ESTABLISHED_USERS_THRESHOLD = 50
_LB_ESTABLISHED_LISTENS_THRESHOLD = 500
_LB_FAST_PASS_USERS_THRESHOLD = 250
_LB_FAST_PASS_LISTENS_THRESHOLD = 2500
_LLM_HUMAN_PASS_THRESHOLD = 0.6
_LLM_AI_SLOP_THRESHOLD = 0.35

_AI_EXACT_TAGS = frozenset(
    {
        "ai",
        "ai music",
        "ai-generated",
        "ai generated",
        "ai artist",
        "ai slop",
        "artificial intelligence",
        "generative ai",
        "suno",
        "suno ai",
        "udio",
        "udio ai",
        "boomy",
    }
)

_AI_DISAMBIGUATION_RE = re.compile(
    r"\b(?:ai[- ]generated|ai artist|ai music|artificial intelligence|suno|udio|ai slop)\b",
    re.IGNORECASE,
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_TIEBREAKER_SYSTEM_PROMPT = (
    "You evaluate whether a music artist is likely a real human artist or an AI-generated "
    "streaming-farm / ghost artist.\n"
    "You are given factual metadata signals from MusicBrainz, ListenBrainz, and optional track "
    "titles or distributor hints.\n"
    "Be conservative about false positives on real indie/regional/underground artists, but flag "
    "obvious AI slop patterns (generic SEO-stuffed names, massive post-2023 album spam, "
    "formulaic mood-playlist titles).\n"
    'Respond ONLY with compact JSON: {"human_confidence": 0.0, "reason": "one concise sentence"}\n'
    "Rules:\n"
    "- human_confidence must be a float from 0.0 (definitely AI slop) to 1.0 (definitely human).\n"
    "- reason must be <= 140 characters, factual, no markdown."
)


@dataclass(frozen=True)
class ArtistVerificationResult:
    verdict: ArtistVerdictRecord
    cached: bool


def _find_ai_markers(profile: ArtistProfile | None) -> list[str]:
    if profile is None:
        return []
    matches: list[str] = []
    for tag in profile.tags:
        lowered = tag.strip().lower()
        if lowered in _AI_EXACT_TAGS:
            matches.append(f"tag:{lowered}")
    if profile.disambiguation and _AI_DISAMBIGUATION_RE.search(profile.disambiguation):
        matches.append(f"disambiguation:{profile.disambiguation}")
    return matches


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


def _build_tiebreaker_prompt(
    artist_name: str,
    signals: dict[str, Any],
    track_titles: Sequence[str],
) -> str:
    payload: dict[str, Any] = {
        "artist_name": artist_name,
        "musicbrainz_found": signals.get("mb_found"),
        "artist_type": signals.get("artist_type"),
        "country": signals.get("country"),
        "disambiguation": signals.get("disambiguation"),
        "begin_year": signals.get("begin_year"),
        "earliest_release_year": signals.get("earliest_release_year"),
        "release_group_count": signals.get("release_group_count"),
        "max_albums_in_post_2023_year": signals.get("max_albums_in_post_2023_year"),
        "tags": signals.get("tags", []),
        "lb_top_track_users": signals.get("lb_top_track_users"),
        "lb_top_tracks_listens": signals.get("lb_top_tracks_listens"),
        "distributor": signals.get("distributor"),
        "release_velocity_12m": signals.get("release_velocity_12m"),
        "sample_tracks": list(track_titles)[:8],
    }
    return json.dumps(payload, ensure_ascii=False)


class ArtistVerificationService:
    """Anti-AI-Slop artist verifier (MusicBrainz + ListenBrainz + Gemma-4 tie-breaker)."""

    def __init__(
        self,
        *,
        mb_client: MusicKnowledgeClient,
        lb_client: ListenBrainzDiscoveryClient,
        repository: ArtistVerdictRepository,
        llm_client: LLMClient | None = None,
    ) -> None:
        self._mb = mb_client
        self._lb = lb_client
        self._repo = repository
        self._llm = llm_client

    async def verify_artist(
        self,
        artist_name: str,
        *,
        mbid: str | None = None,
        track_titles: Sequence[str] = (),
        distributor: str | None = None,
        release_velocity_12m: int | None = None,
        refresh: bool = False,
        fast_mode: bool = False,
    ) -> ArtistVerificationResult:
        clean_name = artist_name.strip()
        if not clean_name:
            raise DomainError("Artist name cannot be empty")

        artist_key = normalize_artist_key(clean_name)
        existing = self._repo.get_verdict(artist_key)
        if existing is None and mbid:
            existing = self._repo.get_verdict_by_mbid(mbid)

        if existing is not None:
            if existing.source in {"manual", "blocklist"}:
                return ArtistVerificationResult(verdict=existing, cached=True)
            if not refresh:
                return ArtistVerificationResult(verdict=existing, cached=True)

        resolved_mbid = mbid.strip() if mbid and mbid.strip() else None
        if resolved_mbid is None:
            hit = await self._mb.find_artist(clean_name)
            if hit is not None:
                resolved_mbid = hit.mbid

        if resolved_mbid is not None and existing is None:
            # Check MBID-keyed manual/cached verdict after resolving MBID
            mbid_verdict = self._repo.get_verdict_by_mbid(resolved_mbid)
            if mbid_verdict is not None and (
                mbid_verdict.source in {"manual", "blocklist"} or not refresh
            ):
                return ArtistVerificationResult(verdict=mbid_verdict, cached=True)

        lb_max_users = 0
        lb_total_listens = 0
        lb_track_names: list[str] = []
        if resolved_mbid is not None:
            try:
                top_recordings = await self._lb.get_top_recordings_for_artist(
                    resolved_mbid, limit=10
                )
                lb_max_users = max((r.total_user_count for r in top_recordings), default=0)
                lb_total_listens = sum(r.total_listen_count for r in top_recordings)
                lb_track_names = [r.recording_name for r in top_recordings[:6]]
            except UpstreamError as exc:
                logger.warning(
                    "ListenBrainz popularity lookup failed for %s (%s): %s",
                    clean_name,
                    resolved_mbid,
                    exc.message,
                )

        lb_fast_pass = fast_mode and (
            lb_max_users >= _LB_FAST_PASS_USERS_THRESHOLD
            or lb_total_listens >= _LB_FAST_PASS_LISTENS_THRESHOLD
        )

        profile: ArtistProfile | None = None
        if resolved_mbid is not None and not lb_fast_pass:
            try:
                profile = await self._mb.get_artist_profile(resolved_mbid)
            except UpstreamError as exc:
                if lb_max_users >= _LB_ESTABLISHED_USERS_THRESHOLD or (
                    lb_total_listens >= _LB_ESTABLISHED_LISTENS_THRESHOLD
                ):
                    logger.warning(
                        "MusicBrainz profile lookup failed for %s (%s), relying on LB history: %s",
                        clean_name,
                        resolved_mbid,
                        exc.message,
                    )
                else:
                    raise

        canonical_name = profile.name if profile is not None else clean_name
        ai_markers = _find_ai_markers(profile)
        earliest_year = profile.earliest_known_year if profile is not None else None
        max_post_2023_albums = profile.max_albums_in_post_2023_year if profile is not None else 0
        provenance_urls = list(profile.provenance_urls) if profile is not None else []
        member_rel_count = len(profile.member_or_related_artists) if profile is not None else 0
        label_count = len(profile.labels) if profile is not None else 0

        signals: dict[str, Any] = {
            "mbid": resolved_mbid,
            "mb_found": profile is not None,
            "artist_type": profile.artist_type if profile else None,
            "country": profile.country if profile else None,
            "disambiguation": profile.disambiguation if profile else None,
            "begin_year": profile.begin_year if profile else None,
            "earliest_release_year": profile.earliest_release_year if profile else None,
            "earliest_known_year": earliest_year,
            "release_group_count": len(profile.release_groups) if profile else 0,
            "max_albums_in_post_2023_year": max_post_2023_albums,
            "member_or_related_count": member_rel_count,
            "label_count": label_count,
            "provenance_urls": provenance_urls[:5],
            "tags": list(profile.tags[:10]) if profile else [],
            "ai_tag_matches": ai_markers,
            "lb_top_track_users": lb_max_users,
            "lb_top_tracks_listens": lb_total_listens,
            "distributor": distributor.strip() if distributor and distributor.strip() else None,
            "release_velocity_12m": release_velocity_12m,
        }

        # 1. Explicit AI-slop rejection rules
        if ai_markers:
            record = self._repo.upsert_verdict(
                artist_key=artist_key,
                artist_name=canonical_name,
                mbid=resolved_mbid,
                verdict="ai_slop",
                confidence=0.95,
                source="provenance_rules",
                signals=signals,
                reason=f"Flagged by MusicBrainz AI markers ({', '.join(ai_markers[:3])})",
            )
            return ArtistVerificationResult(verdict=record, cached=False)

        high_velocity = (
            release_velocity_12m is not None
            and release_velocity_12m >= _HIGH_VELOCITY_ALBUMS_PER_YEAR
        ) or (
            max_post_2023_albums >= _HIGH_VELOCITY_ALBUMS_PER_YEAR
            and (earliest_year is None or earliest_year >= _PRE_AI_ERA_CUTOFF_YEAR)
        )
        if high_velocity:
            velocity = release_velocity_12m or max_post_2023_albums
            record = self._repo.upsert_verdict(
                artist_key=artist_key,
                artist_name=canonical_name,
                mbid=resolved_mbid,
                verdict="ai_slop",
                confidence=0.9,
                source="provenance_rules",
                signals=signals,
                reason=(
                    f"High post-2023 release velocity "
                    f"({velocity} albums/year without pre-2023 history)"
                ),
            )
            return ArtistVerificationResult(verdict=record, cached=False)

        # 2. Instant human pass rules
        human_reasons: list[str] = []
        confidence = 0.0

        if earliest_year is not None and earliest_year < _PRE_AI_ERA_CUTOFF_YEAR:
            human_reasons.append(f"pre-2023 MusicBrainz history ({earliest_year})")
            confidence = max(confidence, 0.95 if earliest_year < 2020 else 0.90)

        if member_rel_count > 0 or label_count > 0 or provenance_urls:
            rel_parts: list[str] = []
            if member_rel_count > 0:
                rel_parts.append(f"{member_rel_count} artist rels")
            if label_count > 0:
                rel_parts.append(f"{label_count} label rels")
            if provenance_urls:
                rel_parts.append(f"{len(provenance_urls)} external links")
            human_reasons.append(f"MusicBrainz provenance ({', '.join(rel_parts)})")
            confidence = max(confidence, 0.88)

        if (
            lb_max_users >= _LB_ESTABLISHED_USERS_THRESHOLD
            or lb_total_listens >= _LB_ESTABLISHED_LISTENS_THRESHOLD
        ):
            human_reasons.append(
                "established ListenBrainz history "
                f"({lb_max_users} users, {lb_total_listens} listens)"
            )
            confidence = max(confidence, 0.85)

        if human_reasons:
            record = self._repo.upsert_verdict(
                artist_key=artist_key,
                artist_name=canonical_name,
                mbid=resolved_mbid,
                verdict="human",
                confidence=confidence,
                source="provenance_rules",
                signals=signals,
                reason="Verified human: " + "; ".join(human_reasons),
            )
            return ArtistVerificationResult(verdict=record, cached=False)

        # 3. Suspect -> Gemma-4 tie-breaker (with deterministic fallback)
        sample_tracks = list(track_titles) or lb_track_names
        if self._llm is not None:
            try:
                raw_reply = await self._llm.complete(
                    system=_TIEBREAKER_SYSTEM_PROMPT,
                    user=_build_tiebreaker_prompt(canonical_name, signals, sample_tracks),
                    max_tokens=160,
                    temperature=0.1,
                )
                parsed = _extract_json_object(raw_reply)
                if parsed is not None and isinstance(parsed.get("human_confidence"), (int, float)):
                    llm_conf = max(0.0, min(1.0, float(parsed["human_confidence"])))
                    llm_reason = str(parsed.get("reason") or "").strip()[:200] or (
                        "Evaluated by LLM provenance tie-breaker"
                    )
                    if llm_conf >= _LLM_HUMAN_PASS_THRESHOLD:
                        verdict: VerdictValue = "human"
                    elif llm_conf < _LLM_AI_SLOP_THRESHOLD:
                        verdict = "ai_slop"
                    else:
                        verdict = "suspect"

                    record = self._repo.upsert_verdict(
                        artist_key=artist_key,
                        artist_name=canonical_name,
                        mbid=resolved_mbid,
                        verdict=verdict,
                        confidence=round(llm_conf, 3),
                        source="llm",
                        signals=signals,
                        reason=llm_reason,
                    )
                    return ArtistVerificationResult(verdict=record, cached=False)
                logger.warning(
                    "LLM tie-breaker returned unparseable payload for %s", canonical_name
                )
            except UpstreamError as exc:
                logger.warning(
                    "LLM tie-breaker failed for %s, falling back to suspect verdict: %s",
                    canonical_name,
                    exc.message,
                )

        fallback_reason = (
            "No MusicBrainz match found; insufficient provenance metadata"
            if profile is None
            else "Post-2023 MusicBrainz entry with thin metadata; needs verification"
        )
        record = self._repo.upsert_verdict(
            artist_key=artist_key,
            artist_name=canonical_name,
            mbid=resolved_mbid,
            verdict="suspect",
            confidence=0.45,
            source="provenance_rules",
            signals=signals,
            reason=fallback_reason,
        )
        return ArtistVerificationResult(verdict=record, cached=False)

    def set_manual_verdict(
        self,
        *,
        artist_name: str,
        verdict: VerdictValue,
        reason: str | None = None,
        mbid: str | None = None,
    ) -> ArtistVerdictRecord:
        clean_name = artist_name.strip()
        if not clean_name:
            raise DomainError("Artist name cannot be empty")
        clean_reason = (
            reason.strip() if reason and reason.strip() else f"Manually marked as {verdict}"
        )
        return self._repo.upsert_verdict(
            artist_name=clean_name,
            mbid=mbid,
            verdict=verdict,
            confidence=1.0,
            source="manual",
            signals={"manual_override": True},
            reason=clean_reason,
        )

    def list_verdicts(
        self, *, verdict: VerdictValue | None = None, limit: int = 100
    ) -> list[ArtistVerdictRecord]:
        return self._repo.list_verdicts(verdict=verdict, limit=limit)
