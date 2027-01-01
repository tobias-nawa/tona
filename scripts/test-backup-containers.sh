#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Run real container integration tests for remote backup targets (S3 via VersityGW Apache-2.0,
# WebDAV and SFTP via rclone MIT). Supports both docker and rootless podman; zero MinIO.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

S3_IMAGE="ghcr.io/versity/versitygw:v1.0.20@sha256:c2f9b9289d237b85736214dfbef376b7d092b8540e1456d547aaa35dd03ad0b3"
RCLONE_IMAGE="docker.io/rclone/rclone:1.73.5@sha256:1619a625f845e169c34b952cf40c483c0392965b821c5155cde8cbfd35254a96"

pick_runtime() {
  if [ -n "${CONTAINER_RUNTIME:-}" ]; then
    echo "$CONTAINER_RUNTIME"
    return
  fi
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo "docker"
    return
  fi
  if command -v podman >/dev/null 2>&1; then
    echo "podman"
    return
  fi
  echo "error: neither docker nor podman is available" >&2
  exit 1
}

RUNTIME="$(pick_runtime)"
IS_PODMAN=0
if [ "$RUNTIME" = "podman" ] || grep -qi podman < <("$RUNTIME" --version 2>&1); then
  IS_PODMAN=1
fi

MOUNT_OPT="rw"
KEY_OPT="ro"
if [ "$IS_PODMAN" -eq 1 ] || [ -e /sys/fs/selinux/enforce ]; then
  MOUNT_OPT="rw,Z"
  KEY_OPT="ro,Z"
fi

# Rootful Docker writes root-owned files into bind mounts unless run as the host UID/GID.
# Rootless Podman maps container UID 0 to the invoking user automatically.
USER_ARGS=(-e HOME=/tmp)
if [ "$IS_PODMAN" -eq 0 ] && [ "$(id -u)" -ne 0 ]; then
  USER_ARGS+=(--user "$(id -u):$(id -g)")
fi

WORK_BASE="$ROOT/work/tmp"
mkdir -p "$WORK_BASE"
TMPDIR_IT="$(mktemp -d "$WORK_BASE/backup-it-XXXXXX")"
S3_NAME="tona-it-s3-$$"
DAV_NAME="tona-it-dav-$$"
SFTP_NAME="tona-it-sftp-$$"

cleanup() {
  "$RUNTIME" rm -f "$S3_NAME" "$DAV_NAME" "$SFTP_NAME" >/dev/null 2>&1 || true
  if [ -d "$TMPDIR_IT" ] && ! rm -rf "$TMPDIR_IT" 2>/dev/null; then
    "$RUNTIME" run --rm -v "${TMPDIR_IT}:/cleanup:${MOUNT_OPT}" \
      --entrypoint /bin/sh "$RCLONE_IMAGE" \
      -c 'rm -rf /cleanup/* /cleanup/.[!.]* /cleanup/..?*' >/dev/null 2>&1 || true
    rm -rf "$TMPDIR_IT" || true
  fi
}
trap cleanup EXIT INT TERM

wait_http() {
  local host="$1" port="$2" label="$3"
  for _ in $(seq 1 60); do
    if python3 - "$host" "$port" <<'PY' 2>/dev/null
import http.client, sys
conn = http.client.HTTPConnection(sys.argv[1], int(sys.argv[2]), timeout=1.0)
try:
    conn.request("GET", "/")
    resp = conn.getresponse()
    resp.read()
    sys.exit(0 if 100 <= resp.status < 600 else 1)
finally:
    conn.close()
PY
    then
      return 0
    fi
    sleep 0.25
  done
  echo "error: timed out waiting for $label on $host:$port" >&2
  return 1
}

wait_sftp() {
  local host="$1" port="$2" label="$3"
  for _ in $(seq 1 60); do
    if python3 - "$host" "$port" <<'PY' 2>/dev/null
import socket, sys
with socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=1.0) as s:
    s.settimeout(1.0)
    banner = s.recv(64)
    sys.exit(0 if banner.startswith(b"SSH-2.0-") else 1)
PY
    then
      return 0
    fi
    sleep 0.25
  done
  echo "error: timed out waiting for $label on $host:$port" >&2
  return 1
}

read -r S3_PORT DAV_PORT SFTP_PORT < <(
  python3 -c '
import socket
socks = [socket.socket() for _ in range(3)]
for s in socks:
    s.bind(("127.0.0.1", 0))
print(*(s.getsockname()[1] for s in socks))
for s in socks:
    s.close()
'
)

rand_hex() {
  python3 -c 'import secrets; print(secrets.token_hex(12))'
}

S3_ACCESS="tona-$(rand_hex)"
S3_SECRET="tona-$(rand_hex)"
DAV_PASS="tona-$(rand_hex)"
SFTP_PASS="tona-$(rand_hex)"

S3_DATA="$TMPDIR_IT/s3-data"
S3_META="$TMPDIR_IT/s3-meta"
DAV_DATA="$TMPDIR_IT/dav-data"
SFTP_DATA="$TMPDIR_IT/sftp-data"
SFTP_KEYS="$TMPDIR_IT/sftp-keys"
mkdir -p "$S3_DATA/tona-backups" "$S3_META" "$DAV_DATA" "$SFTP_DATA" "$SFTP_KEYS"
chmod 777 "$S3_DATA" "$S3_DATA/tona-backups" "$S3_META" "$DAV_DATA" "$SFTP_DATA"

KEY_ARGS=()
SFTP_KEY_FILE=""
if command -v ssh-keygen >/dev/null 2>&1; then
  ssh-keygen -q -t ed25519 -N "" -f "$SFTP_KEYS/id_ed25519"
  cp "$SFTP_KEYS/id_ed25519.pub" "$SFTP_KEYS/authorized_keys"
  chmod 644 "$SFTP_KEYS/authorized_keys"
  SFTP_KEY_FILE="$SFTP_KEYS/id_ed25519"
  KEY_ARGS=(-v "$SFTP_KEYS:/keys:${KEY_OPT}")
fi

echo "backup-it: starting VersityGW (S3) on 127.0.0.1:$S3_PORT ..."
"$RUNTIME" run -d --rm --name "$S3_NAME" \
  "${USER_ARGS[@]}" \
  -p "127.0.0.1:${S3_PORT}:7070" \
  -v "${S3_DATA}:/data:${MOUNT_OPT}" \
  -v "${S3_META}:/meta:${MOUNT_OPT}" \
  "$S3_IMAGE" \
  --access "${S3_ACCESS}" --secret "${S3_SECRET}" --region "us-east-1" --port ":7070" \
  posix --sidecar /meta --disableotmp /data >/dev/null

echo "backup-it: starting rclone (WebDAV) on 127.0.0.1:$DAV_PORT ..."
"$RUNTIME" run -d --rm --name "$DAV_NAME" \
  "${USER_ARGS[@]}" \
  -p "127.0.0.1:${DAV_PORT}:8080" \
  -v "${DAV_DATA}:/data:${MOUNT_OPT}" \
  "$RCLONE_IMAGE" \
  --config /dev/null --cache-dir /tmp \
  serve webdav /data --addr :8080 --user "tona-dav" --pass "${DAV_PASS}" >/dev/null

echo "backup-it: starting rclone (SFTP) on 127.0.0.1:$SFTP_PORT ..."
SFTP_CMD=(--config /dev/null --cache-dir /tmp serve sftp /data --addr :2022 --user "tona-sftp" --pass "${SFTP_PASS}")
if [ -n "$SFTP_KEY_FILE" ]; then
  SFTP_CMD+=(--authorized-keys /keys/authorized_keys)
fi
"$RUNTIME" run -d --rm --name "$SFTP_NAME" \
  "${USER_ARGS[@]}" \
  -p "127.0.0.1:${SFTP_PORT}:2022" \
  -v "${SFTP_DATA}:/data:${MOUNT_OPT}" \
  "${KEY_ARGS[@]}" \
  "$RCLONE_IMAGE" \
  "${SFTP_CMD[@]}" >/dev/null

wait_http 127.0.0.1 "$S3_PORT" "VersityGW S3"
wait_http 127.0.0.1 "$DAV_PORT" "rclone WebDAV"
wait_sftp 127.0.0.1 "$SFTP_PORT" "rclone SFTP"

echo "backup-it: running Go container integration tests ..."
TONA_TEST_S3_ENDPOINT="http://127.0.0.1:${S3_PORT}" \
TONA_TEST_S3_BUCKET="tona-backups" \
TONA_TEST_S3_REGION="us-east-1" \
TONA_TEST_S3_ACCESS_KEY="${S3_ACCESS}" \
TONA_TEST_S3_SECRET_KEY="${S3_SECRET}" \
TONA_TEST_WEBDAV_URL="http://127.0.0.1:${DAV_PORT}" \
TONA_TEST_WEBDAV_USER="tona-dav" \
TONA_TEST_WEBDAV_PASS="${DAV_PASS}" \
TONA_TEST_SFTP_HOST="127.0.0.1" \
TONA_TEST_SFTP_PORT="${SFTP_PORT}" \
TONA_TEST_SFTP_USER="tona-sftp" \
TONA_TEST_SFTP_PASS="${SFTP_PASS}" \
TONA_TEST_SFTP_KEY_FILE="${SFTP_KEY_FILE}" \
GOTOOLCHAIN=auto GOMAXPROCS=2 nice -n 15 "$ROOT/scripts/go.sh" -C "$ROOT/app" \
  test -tags integration -p 2 -race -count=1 -v -run TestIntegration ./internal/backup/...
