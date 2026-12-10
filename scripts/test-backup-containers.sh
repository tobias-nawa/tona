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
WORK_BASE="$ROOT/work/tmp"
mkdir -p "$WORK_BASE"
TMPDIR_IT="$(mktemp -d "$WORK_BASE/backup-it-XXXXXX")"
S3_NAME="tona-it-s3-$$"
DAV_NAME="tona-it-dav-$$"
SFTP_NAME="tona-it-sftp-$$"

cleanup() {
  "$RUNTIME" rm -f "$S3_NAME" "$DAV_NAME" "$SFTP_NAME" >/dev/null 2>&1 || true
  rm -rf "$TMPDIR_IT"
}
trap cleanup EXIT

find_free_port() {
  python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'
}

wait_tcp() {
  local host="$1" port="$2" label="$3"
  for _ in $(seq 1 60); do
    if python3 -c "import socket,sys; s=socket.create_connection(('$host',$port),0.5); s.close()" 2>/dev/null; then
      return 0
    fi
    sleep 0.25
  done
  echo "error: timed out waiting for $label on $host:$port" >&2
  return 1
}

S3_PORT="$(find_free_port)"
DAV_PORT="$(find_free_port)"
SFTP_PORT="$(find_free_port)"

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
  KEY_ARGS=(-v "$SFTP_KEYS:/keys:ro,Z")
fi

MOUNT_OPT="rw"
if [ "$RUNTIME" = "podman" ] || [ -e /sys/fs/selinux/enforce ]; then
  MOUNT_OPT="rw,Z"
fi

echo "backup-it: starting VersityGW (S3) on 127.0.0.1:$S3_PORT ..."
"$RUNTIME" run -d --rm --name "$S3_NAME" \
  -p "127.0.0.1:${S3_PORT}:7070" \
  -v "${S3_DATA}:/data:${MOUNT_OPT}" \
  -v "${S3_META}:/meta:${MOUNT_OPT}" \
  "$S3_IMAGE" \
  --access "${S3_ACCESS}" --secret "${S3_SECRET}" --region "us-east-1" --port ":7070" \
  posix --sidecar /meta --disableotmp /data >/dev/null

echo "backup-it: starting rclone (WebDAV) on 127.0.0.1:$DAV_PORT ..."
"$RUNTIME" run -d --rm --name "$DAV_NAME" \
  -p "127.0.0.1:${DAV_PORT}:8080" \
  -v "${DAV_DATA}:/data:${MOUNT_OPT}" \
  "$RCLONE_IMAGE" \
  serve webdav /data --addr :8080 --user "tona-dav" --pass "${DAV_PASS}" >/dev/null

echo "backup-it: starting rclone (SFTP) on 127.0.0.1:$SFTP_PORT ..."
SFTP_CMD=(serve sftp /data --addr :2022 --user "tona-sftp" --pass "${SFTP_PASS}")
if [ -n "$SFTP_KEY_FILE" ]; then
  SFTP_CMD+=(--authorized-keys /keys/authorized_keys)
fi
"$RUNTIME" run -d --rm --name "$SFTP_NAME" \
  -p "127.0.0.1:${SFTP_PORT}:2022" \
  -v "${SFTP_DATA}:/data:${MOUNT_OPT}" \
  "${KEY_ARGS[@]}" \
  "$RCLONE_IMAGE" \
  "${SFTP_CMD[@]}" >/dev/null

wait_tcp 127.0.0.1 "$S3_PORT" "VersityGW S3"
wait_tcp 127.0.0.1 "$DAV_PORT" "rclone WebDAV"
wait_tcp 127.0.0.1 "$SFTP_PORT" "rclone SFTP"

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
