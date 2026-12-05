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
    db_path: str = "data/servertools.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
