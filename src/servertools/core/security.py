import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Query, Security, status
from fastapi.security import APIKeyHeader

from servertools.core.config import Settings, get_settings

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(
    provided_key: Annotated[str | None, Security(_api_key_header)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Enforce X-API-Key when API_KEY is configured; no-op when unset (local dev)."""
    if not settings.api_key:
        return
    if not provided_key or not secrets.compare_digest(provided_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


def extract_listenbrainz_token(
    authorization: str | None = None,
    token_query: str | None = None,
) -> str | None:
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() in {"token", "bearer"}:
            return parts[1].strip()
    if token_query:
        return token_query.strip()
    return None


def is_valid_listenbrainz_token(token: str | None, settings: Settings) -> bool:
    if not settings.api_key:
        return True
    if not token:
        return False
    return secrets.compare_digest(token, settings.api_key)


def verify_listenbrainz_token(
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: Annotated[str | None, Header()] = None,
    token: Annotated[str | None, Query()] = None,
) -> None:
    """Enforce ListenBrainz 'Authorization: Token <API_KEY>' when API_KEY is set."""
    provided = extract_listenbrainz_token(authorization=authorization, token_query=token)
    if not is_valid_listenbrainz_token(provided, settings):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing ListenBrainz token",
        )


def verify_webhook_api_key(
    provided_header: Annotated[str | None, Security(_api_key_header)],
    settings: Annotated[Settings, Depends(get_settings)],
    api_key: Annotated[str | None, Query()] = None,
) -> None:
    """Enforce API_KEY via X-API-Key header or ?api_key= query param (for webhooks)."""
    if not settings.api_key:
        return
    provided = provided_header or api_key
    if not provided or not secrets.compare_digest(provided, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
