from pydantic import BaseModel


class TrackRecommendation(BaseModel):
    name: str
    url: str | None = None


class MusicRecommendationResponse(BaseModel):
    artist: str
    artist_url: str | None = None
    track: TrackRecommendation | None = None
    bio: str
    tags: list[str]
    trace: list[str] | None = None
    date: str | None = None
