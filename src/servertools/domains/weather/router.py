from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Query

from servertools.core.config import Settings, get_settings
from servertools.core.llm import DeepInfraClient
from servertools.domains.weather.client import MetEireannClient
from servertools.domains.weather.schemas import WeatherSummaryResponse
from servertools.domains.weather.service import WeatherCache, WeatherService

router = APIRouter(prefix="/weather", tags=["weather"])

_weather_cache: WeatherCache = {}


async def get_weather_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[WeatherService]:
    async with httpx.AsyncClient(timeout=15.0) as http_client:
        weather_client = MetEireannClient(http_client=http_client)
        llm_client = DeepInfraClient(
            api_key=settings.deepinfra_api_key,
            model=settings.deepinfra_model,
            http_client=http_client,
        )
        yield WeatherService(
            weather_client=weather_client,
            llm_client=llm_client,
            cache=_weather_cache,
            cache_ttl_seconds=settings.weather_cache_ttl_seconds,
        )


@router.get("/summary", response_model=WeatherSummaryResponse)
async def get_weather_summary(
    service: Annotated[WeatherService, Depends(get_weather_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    lat: Annotated[
        float | None, Query(ge=-90.0, le=90.0, description="Latitude (defaults to Dublin)")
    ] = None,
    lon: Annotated[
        float | None, Query(ge=-180.0, le=180.0, description="Longitude (defaults to Dublin)")
    ] = None,
    refresh: Annotated[
        bool, Query(description="Bypass the forecast cache and regenerate the summary")
    ] = False,
) -> WeatherSummaryResponse:
    target_lat = lat if lat is not None else settings.weather_default_lat
    target_lon = lon if lon is not None else settings.weather_default_lon
    result = await service.get_summary(target_lat, target_lon, refresh=refresh)
    return WeatherSummaryResponse(
        temp_c=result.temp_c,
        summary=result.summary,
        symbol=result.symbol,
        fallback=result.fallback,
        updated_at=result.updated_at.isoformat(),
    )
