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
    music_username: str = "servertools"
    musicbrainz_user_agent: str = "servertools/0.1.0 (https://github.com/hjujgfg/servertools)"
    listenbrainz_base_url: str = "https://api.listenbrainz.org"
    listenbrainz_labs_base_url: str = "https://labs.api.listenbrainz.org"
    listenbrainz_token: str = ""
    listenbrainz_similar_artists_algorithm: str = (
        "session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30"
    )
    listenbrainz_similar_recordings_algorithm: str = (
        "session_based_days_7500_session_300_contribution_5_threshold_15_limit_50_skip_30"
    )
    music_default_mix_size: int = 16
    deepinfra_api_key: str = ""
    deepinfra_model: str = "google/gemma-4-31B-it"
    weather_default_lat: float = 53.3498
    weather_default_lon: float = -6.2603
    weather_cache_ttl_seconds: int = 1800
    youtube_api_key: str = ""
    youtube_client_id: str = ""
    youtube_client_secret: str = ""
    youtube_refresh_token: str = ""
    music_daily_mix_playlist_id: str = ""
    music_youtube_playlist_privacy: str = "private"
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
