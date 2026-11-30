import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

import httpx

from servertools.core.exceptions import UpstreamError

_MET_EIREANN_URL = "http://openaccess.pf.api.met.ie/metno-wdb2ts/locationforecast"


@dataclass(frozen=True)
class HourlyForecast:
    time: datetime
    temp_c: float
    wind_mps: float
    wind_gust_mps: float | None
    cloudiness_pct: float | None
    precip_mm: float
    precip_prob_pct: float | None
    symbol: str | None


class WeatherForecastClient(Protocol):
    async def get_hourly_forecast(self, lat: float, lon: float) -> list[HourlyForecast]: ...


def _parse_iso_utc(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def _float_attr(elem: ET.Element | None, attr: str) -> float | None:
    if elem is None:
        return None
    val = elem.attrib.get(attr)
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def parse_met_eireann_xml(xml_text: str) -> list[HourlyForecast]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise UpstreamError(f"Failed to parse Met Eireann XML: {exc}") from exc

    points: dict[datetime, dict[str, float | None]] = {}
    intervals: dict[datetime, dict[str, float | str | None]] = {}

    for time_node in root.findall("./product/time"):
        raw_from = time_node.attrib.get("from")
        raw_to = time_node.attrib.get("to")
        if not raw_from or not raw_to:
            continue
        dt_from = _parse_iso_utc(raw_from)
        dt_to = _parse_iso_utc(raw_to)

        loc = time_node.find("location")
        if loc is None:
            continue

        if dt_from == dt_to:
            temp = _float_attr(loc.find("temperature"), "value")
            if temp is None:
                continue
            points[dt_to] = {
                "temp_c": temp,
                "wind_mps": _float_attr(loc.find("windSpeed"), "mps") or 0.0,
                "wind_gust_mps": _float_attr(loc.find("windGust"), "mps"),
                "cloudiness_pct": _float_attr(loc.find("cloudiness"), "percent"),
            }
        elif dt_to - dt_from == timedelta(hours=1):
            precip = loc.find("precipitation")
            symbol = loc.find("symbol")
            intervals[dt_to] = {
                "precip_mm": _float_attr(precip, "value") or 0.0,
                "precip_prob_pct": _float_attr(precip, "probability"),
                "symbol": symbol.attrib.get("id") if symbol is not None else None,
            }

    forecasts: list[HourlyForecast] = []
    for ts in sorted(points):
        pt = points[ts]
        iv = intervals.get(ts, {})
        temp_c = pt["temp_c"]
        wind_mps = pt["wind_mps"]
        if temp_c is None or wind_mps is None:
            continue
        precip_mm = iv.get("precip_mm")
        precip_prob = iv.get("precip_prob_pct")
        symbol = iv.get("symbol")
        forecasts.append(
            HourlyForecast(
                time=ts,
                temp_c=temp_c,
                wind_mps=wind_mps,
                wind_gust_mps=pt["wind_gust_mps"],
                cloudiness_pct=pt["cloudiness_pct"],
                precip_mm=float(precip_mm) if isinstance(precip_mm, (int, float)) else 0.0,
                precip_prob_pct=float(precip_prob)
                if isinstance(precip_prob, (int, float))
                else None,
                symbol=str(symbol) if isinstance(symbol, str) else None,
            )
        )

    if not forecasts:
        raise UpstreamError("Met Eireann returned no forecast data")
    return forecasts


class MetEireannClient:
    """Async client for Met Eireann's open-access locationforecast XML API."""

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._http = http_client

    async def get_hourly_forecast(self, lat: float, lon: float) -> list[HourlyForecast]:
        try:
            response = await self._http.get(
                _MET_EIREANN_URL,
                params={"lat": f"{lat:.4f}", "long": f"{lon:.4f}"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise UpstreamError(f"Met Eireann request failed: {exc}") from exc

        return parse_met_eireann_xml(response.text)
