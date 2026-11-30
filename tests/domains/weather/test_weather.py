import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from servertools.core.exceptions import UpstreamError
from servertools.domains.weather.client import HourlyForecast, parse_met_eireann_xml
from servertools.domains.weather.router import get_weather_service
from servertools.domains.weather.service import WeatherService
from servertools.main import create_app

_SAMPLE_XML = """<?xml version="1.0"?>
<weatherdata>
  <product class="pointData">
    <time datatype="forecast" from="2026-11-30T21:00:00Z" to="2026-11-30T21:00:00Z">
      <location latitude="53.3498" longitude="-6.2603">
        <temperature unit="celsius" value="13.6"/>
        <windSpeed mps="3.2" beaufort="2"/>
        <windGust mps="8.1"/>
        <cloudiness percent="95.0"/>
      </location>
    </time>
    <time datatype="forecast" from="2026-11-30T20:00:00Z" to="2026-11-30T21:00:00Z">
      <location latitude="53.3498" longitude="-6.2603">
        <precipitation unit="mm" value="0.0" probability="5.0"/>
        <symbol id="Cloud" number="4"/>
      </location>
    </time>
    <time datatype="forecast" from="2026-11-30T22:00:00Z" to="2026-11-30T22:00:00Z">
      <location latitude="53.3498" longitude="-6.2603">
        <temperature unit="celsius" value="12.4"/>
        <windSpeed mps="5.0" beaufort="3"/>
        <windGust mps="11.0"/>
        <cloudiness percent="100.0"/>
      </location>
    </time>
    <time datatype="forecast" from="2026-11-30T21:00:00Z" to="2026-11-30T22:00:00Z">
      <location latitude="53.3498" longitude="-6.2603">
        <precipitation unit="mm" value="1.2" probability="80.0"/>
        <symbol id="LightRain" number="9"/>
      </location>
    </time>
  </product>
</weatherdata>
"""


class FakeWeatherClient:
    def __init__(self, forecasts: list[HourlyForecast]) -> None:
        self._forecasts = forecasts
        self.calls: list[tuple[float, float]] = []

    async def get_hourly_forecast(self, lat: float, lon: float) -> list[HourlyForecast]:
        self.calls.append((lat, lon))
        return self._forecasts


class FakeLLMClient:
    def __init__(self, reply: str | None = "rain in 1h", fail: bool = False) -> None:
        self._reply = reply
        self._fail = fail
        self.calls = 0

    async def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
    ) -> str:
        self.calls += 1
        if self._fail:
            raise UpstreamError("DeepInfra down")
        return self._reply or ""


def _sample_forecasts() -> list[HourlyForecast]:
    base = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)
    return [
        HourlyForecast(base, 13.6, 3.0, 7.0, 80.0, 0.0, 5.0, "Cloud"),
        HourlyForecast(base + timedelta(hours=1), 13.0, 4.0, 9.0, 90.0, 0.0, 10.0, "Cloud"),
        HourlyForecast(base + timedelta(hours=2), 12.1, 5.5, 11.0, 100.0, 1.4, 75.0, "LightRain"),
    ]


def test_parse_met_eireann_xml() -> None:
    forecasts = parse_met_eireann_xml(_SAMPLE_XML)
    assert len(forecasts) == 2
    assert forecasts[0].temp_c == 13.6
    assert forecasts[0].symbol == "Cloud"
    assert forecasts[0].precip_mm == 0.0
    assert forecasts[1].temp_c == 12.4
    assert forecasts[1].symbol == "LightRain"
    assert forecasts[1].precip_mm == 1.2
    assert forecasts[1].precip_prob_pct == 80.0


def test_parse_met_eireann_xml_invalid_raises() -> None:
    with pytest.raises(UpstreamError, match="Failed to parse"):
        parse_met_eireann_xml("<not valid xml")


def test_weather_service_llm_summary_and_cache() -> None:
    now = [datetime(2026, 11, 30, 15, 0, tzinfo=UTC)]
    weather_client = FakeWeatherClient(_sample_forecasts())
    llm_client = FakeLLMClient(reply='"rain in 2h."')
    service = WeatherService(
        weather_client=weather_client,
        llm_client=llm_client,
        cache_ttl_seconds=1800,
        clock=lambda: now[0],
    )

    first = asyncio.run(service.get_summary(53.3498, -6.2603))
    assert first.temp_c == 13.6
    assert first.summary == "rain in 2h"
    assert first.symbol == "Cloud"
    assert first.fallback is False
    assert llm_client.calls == 1

    # Cache hit within TTL
    now[0] += timedelta(minutes=10)
    second = asyncio.run(service.get_summary(53.3498, -6.2603))
    assert second == first
    assert llm_client.calls == 1

    # Forced refresh bypasses cache
    asyncio.run(service.get_summary(53.3498, -6.2603, refresh=True))
    assert llm_client.calls == 2

    # Expired TTL triggers fresh fetch
    now[0] += timedelta(minutes=35)
    asyncio.run(service.get_summary(53.3498, -6.2603))
    assert llm_client.calls == 3


def test_weather_service_llm_failure_uses_fallback_with_marker() -> None:
    now = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)
    service = WeatherService(
        weather_client=FakeWeatherClient(_sample_forecasts()),
        llm_client=FakeLLMClient(fail=True),
        clock=lambda: now,
    )

    result = asyncio.run(service.get_summary(53.3498, -6.2603))
    assert result.fallback is True
    assert result.summary == "rain in 2h *"
    assert result.temp_c == 13.6


def test_weather_service_fallback_strong_wind() -> None:
    base = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)
    forecasts = [
        HourlyForecast(base, 11.0, 4.0, 8.0, 50.0, 0.0, 0.0, "PartlyCloud"),
        HourlyForecast(base + timedelta(hours=4), 9.5, 12.0, 19.0, 70.0, 0.0, 0.0, "Cloud"),
    ]
    service = WeatherService(
        weather_client=FakeWeatherClient(forecasts),
        llm_client=FakeLLMClient(fail=True),
        clock=lambda: base,
    )

    result = asyncio.run(service.get_summary(53.3498, -6.2603))
    assert result.fallback is True
    assert result.summary == "evening: strong wind *"


def test_weather_summary_endpoint_defaults_to_dublin() -> None:
    app = create_app()
    fake_weather = FakeWeatherClient(_sample_forecasts())
    fake_service = WeatherService(
        weather_client=fake_weather,
        llm_client=FakeLLMClient(reply="rain in 2h"),
        clock=lambda: datetime(2026, 11, 30, 15, 0, tzinfo=UTC),
    )
    app.dependency_overrides[get_weather_service] = lambda: fake_service

    client = TestClient(app)
    resp = client.get("/api/v1/weather/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["temp_c"] == 13.6
    assert body["summary"] == "rain in 2h"
    assert body["symbol"] == "Cloud"
    assert body["fallback"] is False
    assert fake_weather.calls == [(53.3498, -6.2603)]
