# servertools

Personal automation APIs built with FastAPI + Uvicorn using a vertical-slice (modular monolith) layout.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

## Run

```bash
servertools
# or: uvicorn servertools.main:app --reload
```

OpenAPI docs: `http://127.0.0.1:8000/docs`

## Test & Lint

```bash
pytest
ruff check src tests
```

## Adding a New Domain

Create `src/servertools/domains/<name>/`:
- `schemas.py` — Pydantic request/response models
- `service.py` — pure business logic (no FastAPI imports; raise `DomainError` subclasses)
- `client.py` — optional external API / data adapter
- `router.py` — thin FastAPI `APIRouter` delegating to `service.py`

Mount the router on `api_v1` in `src/servertools/main.py`.

## Deploy (Linux + systemd user service)

```bash
./deploy/setup.sh                    # create .venv, install deps, bootstrap .env, render unit
# edit .env (set API_KEY, LASTFM_API_KEY, LASTFM_USERNAME, HOST/PORT)
./deploy/setup.sh --install-service  # install, enable, and (re)start systemd --user service
```

To keep the user service running after logout / across reboots, run once: `sudo loginctl enable-linger "$USER"`.
Re-running `./deploy/setup.sh --install-service` after `git pull` upgrades dependencies and restarts the service. Logs: `journalctl --user -u servertools -f`.
