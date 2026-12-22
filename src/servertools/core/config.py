from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "servertools"
    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    api_key: str = ""
    lastfm_api_key: str = ""
    lastfm_username: str = ""
    deepinfra_api_key: str = ""
    deepinfra_model: str = "google/gemma-4-31B-it"
    weather_default_lat: float = 53.3498
    weather_default_lon: float = -6.2603
    weather_cache_ttl_seconds: int = 1800
    youtube_api_key: str = ""
    videos_daily_quota_budget: int = 2500
    videos_daily_llm_limit: int = 25
    videos_min_duration_seconds: int = 600
    videos_preferred_languages: str = "en,ru"
    videos_max_search_probes_per_sync: int = 10
    db_path: str = "data/servertools.db"

    @property
    def preferred_video_languages(self) -> tuple[str, ...]:
        return tuple(
            lang.strip().lower()
            for lang in self.videos_preferred_languages.split(",")
            if lang.strip()
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
