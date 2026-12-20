#!/usr/bin/env bash
set -euo pipefail

# Pull latest changes and redeploy servertools via deploy/setup.sh.
# Intended for automated push deploys (e.g. GitHub Actions over SSH) or manual runs.
#
# Usage:
#   ./deploy/update.sh [branch]   # defaults to DEPLOY_BRANCH or "main"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BRANCH="${1:-${DEPLOY_BRANCH:-main}}"
LOCK_FILE="/tmp/servertools-deploy-${USER}.lock"

# Prevent overlapping deploys if two pushes arrive back-to-back.
if command -v flock >/dev/null 2>&1; then
    exec 9>"${LOCK_FILE}"
    echo "==> Acquiring deploy lock (${LOCK_FILE})"
    flock --timeout 120 9
fi

# Non-interactive SSH shells often lack XDG_RUNTIME_DIR / DBUS_SESSION_BUS_ADDRESS,
# which systemctl --user needs to talk to the user systemd instance.
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"

cd "${APP_DIR}"

PREV_SHA="$(git rev-parse --short HEAD)"
echo "==> Updating ${APP_DIR} on branch '${BRANCH}' (current: ${PREV_SHA})"

git fetch origin "${BRANCH}"
git pull --ff-only origin "${BRANCH}"

NEW_SHA="$(git rev-parse --short HEAD)"
echo "==> Now at commit ${NEW_SHA}"

"${SCRIPT_DIR}/setup.sh" --install-service

# Smoke-check /health using HOST/PORT from .env (falling back to defaults).
HEALTH_HOST="127.0.0.1"
HEALTH_PORT="8000"
if [[ -f "${APP_DIR}/.env" ]]; then
    ENV_HOST="$(grep -E '^HOST=' "${APP_DIR}/.env" | tail -n 1 | cut -d= -f2- | tr -d "\"'[:space:]" || true)"
    ENV_PORT="$(grep -E '^PORT=' "${APP_DIR}/.env" | tail -n 1 | cut -d= -f2- | tr -d "\"'[:space:]" || true)"
    if [[ -n "${ENV_HOST}" && "${ENV_HOST}" != "0.0.0.0" && "${ENV_HOST}" != "::" ]]; then
        HEALTH_HOST="${ENV_HOST}"
    fi
    if [[ -n "${ENV_PORT}" ]]; then
        HEALTH_PORT="${ENV_PORT}"
    fi
fi

HEALTH_URL="http://${HEALTH_HOST}:${HEALTH_PORT}/health"
echo "==> Verifying ${HEALTH_URL}"
for attempt in $(seq 1 10); do
    if curl -fsS --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1; then
        echo "==> Deploy succeeded (${PREV_SHA} -> ${NEW_SHA})"
        exit 0
    fi
    sleep 1
done

echo "Error: Health check failed at ${HEALTH_URL} after 10 attempts." >&2
echo "==> Recent service logs:" >&2
journalctl --user -u servertools --no-pager -n 30 >&2 || true
exit 1
