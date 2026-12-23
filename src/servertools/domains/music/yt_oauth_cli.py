import argparse
import secrets
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from servertools.core.config import get_settings

_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_TOKEN_URL = "https://oauth2.googleapis.com/token"
_YOUTUBE_SCOPE = "https://www.googleapis.com/auth/youtube"


def _build_auth_url(*, client_id: str, redirect_uri: str, state: str) -> str:
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": _YOUTUBE_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    }
    return f"{_AUTH_URL}?{urlencode(params)}"


def _wait_for_callback(*, port: int, expected_state: str) -> str:
    captured: dict[str, str | None] = {"code": None, "error": None}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            state = (qs.get("state") or [""])[0]
            error = (qs.get("error") or [None])[0]
            code = (qs.get("code") or [None])[0]

            if error:
                captured["error"] = error
                body = f"OAuth error: {error}. You can close this tab."
            elif state != expected_state:
                captured["error"] = "state_mismatch"
                body = "State mismatch. Please retry."
            elif not code:
                captured["error"] = "missing_code"
                body = "Missing authorization code."
            else:
                captured["code"] = code
                body = "Success! YouTube OAuth authorized. Return to your terminal."

            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", port), Handler)
    try:
        server.handle_request()
    finally:
        server.server_close()

    if captured["error"]:
        raise SystemExit(f"OAuth authorization failed: {captured['error']}")
    if not captured["code"]:
        raise SystemExit("No authorization code received.")
    return captured["code"]


def _exchange_code(
    *, client_id: str, client_secret: str, code: str, redirect_uri: str
) -> dict[str, object]:
    resp = httpx.post(
        _TOKEN_URL,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=20.0,
    )
    if resp.status_code >= 400:
        raise SystemExit(f"Token exchange failed (HTTP {resp.status_code}): {resp.text}")
    return resp.json()


def run_oauth_setup(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="servertools-youtube-oauth",
        description=(
            "One-time helper to obtain a YouTube Data API v3 OAuth 2.0 refresh token "
            "for rolling playlist sync."
        ),
    )
    parser.add_argument("--client-id", default=None, help="Google OAuth Desktop client ID")
    parser.add_argument("--client-secret", default=None, help="Google OAuth client secret")
    parser.add_argument(
        "--port", type=int, default=8765, help="Local loopback port (default: 8765)"
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Paste the redirected URL or code manually instead of running a local callback server",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    client_id = (args.client_id or settings.youtube_client_id).strip()
    client_secret = (args.client_secret or settings.youtube_client_secret).strip()
    if not client_id or not client_secret:
        raise SystemExit(
            "Provide --client-id and --client-secret (or set YOUTUBE_CLIENT_ID / "
            "YOUTUBE_CLIENT_SECRET in .env).\n"
            "Tip: Use a Google Cloud OAuth Desktop app published to 'Production' mode so "
            "the refresh token does not expire after 7 days."
        )

    redirect_uri = f"http://127.0.0.1:{args.port}/callback"
    state = secrets.token_urlsafe(16)
    auth_url = _build_auth_url(client_id=client_id, redirect_uri=redirect_uri, state=state)

    print("1. Open this URL in your browser and approve YouTube playlist access:\n")
    print(f"   {auth_url}\n")

    if args.manual:
        raw = input("2. Paste the full redirected URL (or just the 'code' query value): ").strip()
        if "code=" in raw:
            code = (parse_qs(urlparse(raw).query).get("code") or [""])[0]
        else:
            code = raw
        if not code:
            raise SystemExit("No authorization code provided.")
    else:
        print(f"2. Waiting for OAuth redirect on {redirect_uri} ...")
        code = _wait_for_callback(port=args.port, expected_state=state)

    tokens = _exchange_code(
        client_id=client_id,
        client_secret=client_secret,
        code=code,
        redirect_uri=redirect_uri,
    )
    refresh_token = str(tokens.get("refresh_token") or "").strip()
    if not refresh_token:
        raise SystemExit(
            "Google did not return a refresh_token. Revoke prior app access at "
            "https://myaccount.google.com/permissions and re-run."
        )

    print("\nSuccess! Add these lines to your servertools .env:\n")
    print(f"YOUTUBE_CLIENT_ID={client_id}")
    print(f"YOUTUBE_CLIENT_SECRET={client_secret}")
    print(f"YOUTUBE_REFRESH_TOKEN={refresh_token}")
