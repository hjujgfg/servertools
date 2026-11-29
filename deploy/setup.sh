#!/usr/bin/env bash
set -euo pipefail

# Quick host setup & update script for servertools (systemd user service).
# Usage:
#   ./deploy/setup.sh                    # create .venv, install deps, prepare .env, render unit file
#   ./deploy/setup.sh --install-service  # also install, enable, and (re)start systemd --user service

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVICE_NAME="servertools"
TEMPLATE_FILE="${SCRIPT_DIR}/${SERVICE_NAME}.service.template"
RENDERED_UNIT="${SCRIPT_DIR}/${SERVICE_NAME}.service"
USER_SYSTEMD_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"

INSTALL_SERVICE=false
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-service)
            INSTALL_SERVICE=true
            shift
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '3,8p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

echo "==> App directory: ${APP_DIR}"

# 1. Verify Python >= 3.12
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "Error: ${PYTHON_BIN} not found." >&2
    exit 1
fi

"${PYTHON_BIN}" -c '
import sys
if sys.version_info < (3, 12):
    raise SystemExit(f"Python >= 3.12 required, found {sys.version.split()[0]}")
'

# 2. Create / update virtualenv and install dependencies
if [[ ! -d "${APP_DIR}/.venv" ]]; then
    echo "==> Creating virtualenv at ${APP_DIR}/.venv"
    "${PYTHON_BIN}" -m venv "${APP_DIR}/.venv"
fi

echo "==> Installing dependencies"
"${APP_DIR}/.venv/bin/pip" install --upgrade pip
"${APP_DIR}/.venv/bin/pip" install "${APP_DIR}"

# 3. Bootstrap .env if missing
if [[ ! -f "${APP_DIR}/.env" ]]; then
    echo "==> Creating .env from .env.example (setting APP_ENV=production)"
    sed 's/^APP_ENV=development$/APP_ENV=production/' "${APP_DIR}/.env.example" > "${APP_DIR}/.env"
    chmod 600 "${APP_DIR}/.env"
    echo "    NOTE: Edit ${APP_DIR}/.env and fill in API_KEY / LASTFM_API_KEY / LASTFM_USERNAME."
else
    echo "==> Keeping existing ${APP_DIR}/.env"
fi

# 4. Render systemd user unit from template
echo "==> Rendering ${RENDERED_UNIT}"
sed "s|__APP_DIR__|${APP_DIR}|g" "${TEMPLATE_FILE}" > "${RENDERED_UNIT}"

# 5. Optionally install & start systemd user service
if [[ "${INSTALL_SERVICE}" == true ]]; then
    UNIT_DEST="${USER_SYSTEMD_DIR}/${SERVICE_NAME}.service"
    echo "==> Installing systemd user unit to ${UNIT_DEST}"
    mkdir -p "${USER_SYSTEMD_DIR}"
    install -m 644 "${RENDERED_UNIT}" "${UNIT_DEST}"
    systemctl --user daemon-reload
    systemctl --user enable "${SERVICE_NAME}"
    systemctl --user restart "${SERVICE_NAME}"
    echo "==> Service status:"
    systemctl --user --no-pager status "${SERVICE_NAME}" || true

    if command -v loginctl >/dev/null 2>&1; then
        LINGER="$(loginctl show-user "${USER}" -p Linger --value 2>/dev/null || true)"
        if [[ "${LINGER}" != "yes" ]]; then
            echo ""
            echo "NOTE: User lingering is disabled — service will stop when you log out."
            echo "      To keep it running at boot / after logout, run once:"
            echo "        sudo loginctl enable-linger ${USER}"
        fi
    fi
else
    echo ""
    echo "Setup complete. To install and start the systemd user service:"
    echo "  ./deploy/setup.sh --install-service"
    echo "Or inspect the generated unit file at:"
    echo "  ${RENDERED_UNIT}"
fi
