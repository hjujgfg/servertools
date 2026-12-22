import logging

import uvicorn
from fastapi import APIRouter, Depends, FastAPI

from servertools.core.config import get_settings
from servertools.core.docs import register_dark_docs
from servertools.core.exceptions import register_exception_handlers
from servertools.core.security import verify_api_key
from servertools.domains.health.router import router as health_router
from servertools.domains.music.router import listenbrainz_router
from servertools.domains.music.router import router as music_router
from servertools.domains.music.router import webhook_router as music_webhook_router
from servertools.domains.videos.router import router as videos_router
from servertools.domains.weather.router import router as weather_router


def _configure_logging() -> None:
    app_logger = logging.getLogger("servertools")
    app_logger.setLevel(logging.INFO)
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: [%(name)s] %(message)s"))
        app_logger.addHandler(handler)


def create_app() -> FastAPI:
    _configure_logging()
    settings = get_settings()
    app = FastAPI(title=settings.app_name, docs_url=None)

    register_exception_handlers(app)
    register_dark_docs(app)

    # Public routes (e.g. health/readiness probes)
    app.include_router(health_router)

    # ListenBrainz-compatible scrobble endpoints (/1/validate-token, /1/submit-listens)
    app.include_router(listenbrainz_router)

    # Webhook endpoints (accept X-API-Key header or ?api_key= query param)
    app.include_router(music_webhook_router)

    # Protected domain APIs — mount new vertical slices here
    api_v1 = APIRouter(prefix="/api/v1", dependencies=[Depends(verify_api_key)])
    api_v1.include_router(music_router)
    api_v1.include_router(videos_router)
    api_v1.include_router(weather_router)
    app.include_router(api_v1)

    return app


app = create_app()


def run() -> None:
    settings = get_settings()
    uvicorn.run(
        "servertools.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.app_env == "development",
    )
