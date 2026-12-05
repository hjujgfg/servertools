#!/usr/bin/env bash
set -euo pipefail

# Pull a consistent SQLite snapshot of servertools.db over SSH/Tailscale.
# Usage:
#   ./deploy/backup.sh                 # run backup once right now
#   ./deploy/backup.sh --install-timer # install & enable daily systemd --user timer (points to this repo)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${SCRIPT_DIR}/backup.env"
UNIT_NAME="servertools-backup"
USER_SYSTEMD_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"

INSTALL_TIMER=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-timer)
            INSTALL_TIMER=true
            shift
            ;;
        -h|--help)
            sed -n '3,7p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ "${INSTALL_TIMER}" == true ]]; then
    if [[ ! -f "${ENV_FILE}" ]]; then
        cp "${SCRIPT_DIR}/backup.env.example" "${ENV_FILE}"
        chmod 600 "${ENV_FILE}"
        echo "Created ${ENV_FILE} from backup.env.example."
        echo "Edit it with your Tailscale host & remote DB path, then re-run:"
        echo "  ./deploy/backup.sh --install-timer"
        exit 0
    fi

    RENDERED_SERVICE="${SCRIPT_DIR}/${UNIT_NAME}.service"
    RENDERED_TIMER="${SCRIPT_DIR}/${UNIT_NAME}.timer"

    sed "s|__APP_DIR__|${APP_DIR}|g" \
        "${SCRIPT_DIR}/${UNIT_NAME}.service.template" > "${RENDERED_SERVICE}"
    cp "${SCRIPT_DIR}/${UNIT_NAME}.timer.template" "${RENDERED_TIMER}"

    mkdir -p "${USER_SYSTEMD_DIR}"
    install -m 644 "${RENDERED_SERVICE}" "${USER_SYSTEMD_DIR}/${UNIT_NAME}.service"
    install -m 644 "${RENDERED_TIMER}" "${USER_SYSTEMD_DIR}/${UNIT_NAME}.timer"

    systemctl --user daemon-reload
    systemctl --user enable --now "${UNIT_NAME}.timer"
    echo "==> Installed and enabled ${UNIT_NAME}.timer:"
    systemctl --user list-timers "${UNIT_NAME}.timer" --no-pager || true

    if command -v loginctl >/dev/null 2>&1; then
        LINGER="$(loginctl show-user "${USER}" -p Linger --value 2>/dev/null || true)"
        if [[ "${LINGER}" != "yes" ]]; then
            echo ""
            echo "NOTE: User lingering is disabled — timer won't run while logged out."
            echo "      To enable: sudo loginctl enable-linger ${USER}"
        fi
    fi
    exit 0
fi

# Load config from deploy/backup.env if present
if [[ -f "${ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
fi

: "${BACKUP_REMOTE_HOST:?Set BACKUP_REMOTE_HOST in deploy/backup.env or environment}"
: "${BACKUP_REMOTE_DB:?Set BACKUP_REMOTE_DB in deploy/backup.env or environment}"
BACKUP_LOCAL_DIR="${BACKUP_LOCAL_DIR:-${HOME}/backups/servertools}"
BACKUP_RETENTION_DAYS="${BACKUP_RETENTION_DAYS:-30}"

mkdir -p "${BACKUP_LOCAL_DIR}"

REMOTE_TMP="/tmp/servertools-backup-$(date +%s)-$$.db"
LOCAL_DEST="${BACKUP_LOCAL_DIR}/servertools-$(date +%F).db"

cleanup_remote() {
    ssh -o BatchMode=yes "${BACKUP_REMOTE_HOST}" "rm -f '${REMOTE_TMP}'" >/dev/null 2>&1 || true
}
trap cleanup_remote EXIT

echo "==> Creating online SQLite snapshot on ${BACKUP_REMOTE_HOST}"
ssh -o BatchMode=yes "${BACKUP_REMOTE_HOST}" "python3 - '${BACKUP_REMOTE_DB}' '${REMOTE_TMP}'" <<'PYEOF'
import sqlite3, sys
src_path, dst_path = sys.argv[1], sys.argv[2]
src = sqlite3.connect(src_path)
dst = sqlite3.connect(dst_path)
try:
    src.backup(dst)
finally:
    dst.close()
    src.close()
PYEOF

echo "==> Pulling snapshot to ${LOCAL_DEST}"
scp -q -o BatchMode=yes "${BACKUP_REMOTE_HOST}:${REMOTE_TMP}" "${LOCAL_DEST}"
chmod 600 "${LOCAL_DEST}"

echo "==> Pruning snapshots older than ${BACKUP_RETENTION_DAYS} days"
find "${BACKUP_LOCAL_DIR}" -maxdepth 1 -name 'servertools-*.db' -mtime "+${BACKUP_RETENTION_DAYS}" -delete

echo "==> Done: ${LOCAL_DEST} ($(du -h "${LOCAL_DEST}" | cut -f1))"
