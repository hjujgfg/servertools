import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from servertools.core.exceptions import UpstreamError
from servertools.core.llm import LLMClient
from servertools.domains.weather.client import HourlyForecast, WeatherForecastClient

logger = logging.getLogger("servertools.weather")

_DUBLIN_TZ = ZoneInfo("Europe/Dublin")
_FALLBACK_MARKER = "*"
_FALLBACK_MAX_TTL_SECONDS = 300

_SYSTEM_PROMPT = (
    "You summarize hourly weather forecasts into a single ultra-short label for a tiny phone "
    "home-screen widget.\n"
    "Rules:\n"
    "- Output ONLY 2 to 4 words (lowercase, no quotes, no trailing period, no explanation).\n"
    "- Highlight the most noteworthy thing coming up today: rain timing, strong wind/gusts, "
    "big temperature drop, or calm/dry conditions if nothing notable.\n"
    "- Examples: 'rain in 3h', 'evening: strong wind', 'heavy rain soon', 'dry and mild', "
    "'showers this afternoon', 'chilly clear night'."
)

_SYMBOL_LABELS: dict[str, str] = {
    "Sun": "clear skies",
    "LightCloud": "mostly clear",
    "PartlyCloud": "partly cloudy",
    "Cloud": "cloudy",
    "LightRainSun": "light showers",
    "LightRain": "light rain",
    "Rain": "rainy",
    "HeavyRain": "heavy rain",
    "Drizzle": "drizzle",
    "Fog": "foggy",
    "Snow": "snowy",
    "Sleet": "sleety",
}


@dataclass(frozen=True)
class WeatherSummary:
    temp_c: float
    summary: str
    symbol: str | None
    fallback: bool
    updated_at: datetime


@dataclass(frozen=True)
class _CacheEntry:
    summary: WeatherSummary
    expires_at: datetime


WeatherCache = dict[tuple[float, float], _CacheEntry]


def _daypart(hour: int) -> str:
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    if hour < 22:
        return "evening"
    return "tonight"


def _build_fallback_summary(window: list[HourlyForecast]) -> str:
    current = window[0]

    for idx, slot in enumerate(window):
        prob = slot.precip_prob_pct or 0.0
        if slot.precip_mm >= 0.3 or prob >= 50.0:
            if idx == 0:
                label = "heavy rain" if slot.precip_mm >= 2.0 else "rain now"
            else:
                label = f"rain in {idx}h"
            return f"{label} {_FALLBACK_MARKER}"

    for idx, slot in enumerate(window):
        gust = slot.wind_gust_mps or 0.0
        if slot.wind_mps >= 10.0 or gust >= 16.0:
            if idx == 0:
                return f"strong wind {_FALLBACK_MARKER}"
            local_hour = slot.time.astimezone(_DUBLIN_TZ).hour
            return f"{_daypart(local_hour)}: strong wind {_FALLBACK_MARKER}"

    min_temp = min(slot.temp_c for slot in window)
    if min_temp <= 2.0:
        return f"near freezing {_FALLBACK_MARKER}"

    base = _SYMBOL_LABELS.get(current.symbol or "", "calm weather")
    return f"{base} {_FALLBACK_MARKER}"


def _format_forecast_prompt(window: list[HourlyForecast], now_local: datetime) -> str:
    lines = [f"Current local time (Dublin): {now_local.strftime('%H:%M')}"]
    for idx, slot in enumerate(window):
        t = slot.time.astimezone(_DUBLIN_TZ).strftime("%H:%M")
        gust = f" gust {slot.wind_gust_mps:.0f}" if slot.wind_gust_mps is not None else ""
        prob = f" ({slot.precip_prob_pct:.0f}%)" if slot.precip_prob_pct is not None else ""
        sym = slot.symbol or "unknown"
        lines.append(
            f"+{idx}h {t}: {slot.temp_c:.1f}C, {sym}, "
            f"wind {slot.wind_mps:.1f}m/s{gust}, rain {slot.precip_mm:.1f}mm{prob}"
        )
    return "\n".join(lines)


def _clean_llm_summary(raw: str) -> str:
    first_line = raw.strip().splitlines()[0]
    cleaned = first_line.strip(" \"'`.,;:-")
    return " ".join(cleaned.split())


class WeatherService:
    """Condensed weather summary service with LLM + deterministic fallback (HTTP-agnostic)."""

    def __init__(
        self,
        weather_client: WeatherForecastClient,
        llm_client: LLMClient,
        *,
        cache: WeatherCache | None = None,
        cache_ttl_seconds: int = 1800,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._weather = weather_client
        self._llm = llm_client
        self._cache: WeatherCache = cache if cache is not None else {}
        self._cache_ttl_seconds = cache_ttl_seconds
        self._clock = clock or (lambda: datetime.now(UTC))

    async def get_summary(
        self,
        lat: float,
        lon: float,
        *,
        horizon_hours: int = 18,
        refresh: bool = False,
    ) -> WeatherSummary:
        now = self._clock()
        cache_key = (round(lat, 2), round(lon, 2))

        if not refresh and cache_key in self._cache:
            entry = self._cache[cache_key]
            if now < entry.expires_at:
                return entry.summary

        hourly = await self._weather.get_hourly_forecast(lat, lon)
        cutoff = now - timedelta(hours=1)
        upcoming = [slot for slot in hourly if slot.time >= cutoff]
        window = (upcoming or hourly)[:horizon_hours]

        current = window[0]
        now_local = now.astimezone(_DUBLIN_TZ)
        user_prompt = _format_forecast_prompt(window, now_local)

        fallback = False
        try:
            raw_summary = await self._llm.complete(
                system=_SYSTEM_PROMPT,
                user=user_prompt,
                max_tokens=32,
                temperature=0.2,
            )
            summary_text = _clean_llm_summary(raw_summary)
            if not summary_text:
                raise UpstreamError("Empty summary after cleanup")
        except UpstreamError as exc:
            logger.warning("Weather LLM summary failed, using fallback: %s", exc.message)
            fallback = True
            summary_text = _build_fallback_summary(window)

        result = WeatherSummary(
            temp_c=round(current.temp_c, 1),
            summary=summary_text,
            symbol=current.symbol,
            fallback=fallback,
            updated_at=now_local,
        )

        ttl = (
            min(self._cache_ttl_seconds, _FALLBACK_MAX_TTL_SECONDS)
            if fallback
            else self._cache_ttl_seconds
        )
        self._cache[cache_key] = _CacheEntry(
            summary=result,
            expires_at=now + timedelta(seconds=ttl),
        )
        return result
