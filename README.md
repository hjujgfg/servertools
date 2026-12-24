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
# edit .env (set API_KEY, DEEPINFRA_API_KEY, HOST/PORT)
./deploy/setup.sh --install-service  # install, enable, and (re)start systemd --user service
```

To keep the user service running after logout / across reboots, run once: `sudo loginctl enable-linger "$USER"`.
Re-running `./deploy/setup.sh --install-service` after `git pull` upgrades dependencies and restarts the service (or run `./deploy/update.sh` to do both with locking and a `/health` check). Logs: `journalctl --user -u servertools -f`.

### Automated Push Deploy (GitHub Actions)

Pushing to `main` runs lint + tests in `.github/workflows/deploy.yml` and, on success, deploys via SSH by invoking `deploy/update.sh`.

One-time setup:

1. **Generate a dedicated deploy key** (no passphrase):
   ```bash
   ssh-keygen -t ed25519 -C "servertools-deploy" -f ~/.ssh/servertools_deploy -N ""
   ```
2. **Restrict the public key on the host** in `~/.ssh/authorized_keys` so it can only run `deploy/update.sh`:
   ```text
   command="/absolute/path/to/servertools/deploy/update.sh",no-port-forwarding,no-X11-forwarding,no-agent-forwarding,no-pty ssh-ed25519 AAAA... servertools-deploy
   ```
3. **Add repository Secrets** in GitHub (*Settings → Secrets and variables → Actions*):
   - `DEPLOY_HOST` — host IP or domain
   - `DEPLOY_USER` — Linux username on the host
   - `DEPLOY_SSH_KEY` — contents of `~/.ssh/servertools_deploy` (private key)
   - `DEPLOY_PORT` *(optional)* — SSH port if not `22`
   - `DEPLOY_SSH_KNOWN_HOSTS` *(optional)* — output of `ssh-keyscan -H <host>` to pin the host key
4. *(Optional)* Add repository **Variable** `DEPLOY_APP_DIR` if the repo is not at `~/servertools` (only needed if you don't use `command="..."` in `authorized_keys`).

## Backup SQLite DB (Mini-PC / Tailscale)

Run on the machine pulling backups (uses SQLite's online `.backup()` API over SSH so WAL writes are safe):

```bash
cp deploy/backup.env.example deploy/backup.env
# edit deploy/backup.env (set BACKUP_REMOTE_HOST and BACKUP_REMOTE_DB)
./deploy/backup.sh                   # test a single backup
./deploy/backup.sh --install-timer   # install daily systemd --user timer pointing at this repo
```

Check timer/logs: `systemctl --user list-timers servertools-backup.timer` / `journalctl --user -u servertools-backup`.

## YouTube Discovery Sync Timer

Run manually or install the daily `systemd --user` timer (`deploy/servertools-videos-sync.{service,timer}.template`) on the VPS:

```bash
servertools-videos-sync              # run a single discovery + scoring batch
# render & install systemd user timer:
sed "s|__APP_DIR__|${PWD}|g" deploy/servertools-videos-sync.service.template \
  > ~/.config/systemd/user/servertools-videos-sync.service
install -m 644 deploy/servertools-videos-sync.timer.template \
  ~/.config/systemd/user/servertools-videos-sync.timer
systemctl --user daemon-reload
systemctl --user enable --now servertools-videos-sync.timer
```

## Music Daily Mix & YouTube Music Sync Timer

Generate a Daily Mix manually, run one-time YouTube OAuth setup, or install the daily `systemd --user` timer (`deploy/servertools-music-mix.{service,timer}.template`) on the VPS:

```bash
# One-time YouTube OAuth setup (Google Cloud Desktop app in Production mode):
servertools-youtube-oauth --client-id "<ID>" --client-secret "<SECRET>" --manual

# Run a single Daily Mix + feedback reconciliation + rolling YT Music sync:
servertools-music-daily-mix --sync-youtube

# Render & install daily systemd user timer (06:30):
sed "s|__APP_DIR__|${PWD}|g" deploy/servertools-music-mix.service.template \
  > ~/.config/systemd/user/servertools-music-mix.service
install -m 644 deploy/servertools-music-mix.timer.template \
  ~/.config/systemd/user/servertools-music-mix.timer
systemctl --user daemon-reload
systemctl --user enable --now servertools-music-mix.timer
```
