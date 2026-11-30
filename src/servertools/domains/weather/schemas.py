from pydantic import BaseModel


class WeatherSummaryResponse(BaseModel):
    temp_c: float
    summary: str
    symbol: str | None = None
    fallback: bool
    updated_at: str
