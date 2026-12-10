#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Builds tona-app (CGO_ENABLED=0) into a temporary directory under work/tmp/ and runs the live
# mobile <-> tona-app wire-protocol integration tests for Android (JVM) and/or iOS (SwiftPM).
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)

usage() {
    cat >&2 <<'EOF'
Usage: scripts/test-mobile-wire.sh [--android] [--ios] [--all]

Builds tona-app into work/tmp/ and runs live localhost wire-protocol integration
tests against the real server binary.
EOF
    exit 2
}

run_android=0
run_ios=0

if [ "$#" -eq 0 ]; then
    usage
fi

for arg in "$@"; do
    case "$arg" in
        --android) run_android=1 ;;
        --ios) run_ios=1 ;;
        --all)
            run_android=1
            run_ios=1
            ;;
        -h | --help) usage ;;
        *)
            printf 'test-mobile-wire: unknown option: %s\n' "$arg" >&2
            usage
            ;;
    esac
done

mkdir -p "$repo/work/tmp"
tmp_dir=$(mktemp -d "$repo/work/tmp/mobile-wire.XXXXXX")
cleanup() {
    rm -rf "$tmp_dir"
}
trap cleanup EXIT

server_bin="$tmp_dir/tona-app"
printf 'test-mobile-wire: building tona-app into %s\n' "$server_bin"
CGO_ENABLED=0 GOMAXPROCS="${GOMAXPROCS:-2}" \
    "$repo/scripts/go.sh" -C "$repo/app" build \
    -p "${TONA_GO_BUILD_P:-2}" \
    -trimpath \
    -o "$server_bin" \
    ./cmd/tona-app

export TONA_LIVE_SERVER_BIN="$server_bin"
export TONA_LIVE_SERVER_TMPDIR="$tmp_dir"

if [ "$run_android" -eq 1 ]; then
    printf 'test-mobile-wire: running Android live wire integration tests\n'
    (
        cd "$repo/mobile/android"
        if [ -n "${JAVA_HOME_21_X64:-}" ] && [ -d "${JAVA_HOME_21_X64}" ]; then
            export JAVA_HOME="${JAVA_HOME_21_X64}"
            export PATH="${JAVA_HOME}/bin:${PATH}"
        elif [ -n "${JAVA_HOME_17_X64:-}" ] && [ -d "${JAVA_HOME_17_X64}" ]; then
            export JAVA_HOME="${JAVA_HOME_17_X64}"
            export PATH="${JAVA_HOME}/bin:${PATH}"
        fi
        if [ -z "${ANDROID_HOME:-}" ] && [ -n "${ANDROID_SDK_ROOT:-}" ]; then
            export ANDROID_HOME="${ANDROID_SDK_ROOT}"
        elif [ -z "${ANDROID_HOME:-}" ] && [ -d "/usr/local/lib/android/sdk" ]; then
            export ANDROID_HOME="/usr/local/lib/android/sdk"
            export ANDROID_SDK_ROOT="${ANDROID_HOME}"
        elif [ -z "${ANDROID_HOME:-}" ] && [ -d "${HOME}/Android/Sdk" ]; then
            export ANDROID_HOME="${HOME}/Android/Sdk"
            export ANDROID_SDK_ROOT="${ANDROID_HOME}"
        fi
        chmod +x ./gradlew
        ./gradlew --no-daemon \
            --max-workers="${TONA_GRADLE_MAX_WORKERS:-2}" \
            "-Dorg.gradle.jvmargs=${TONA_GRADLE_JVMARGS:--Xmx1536m}" \
            --stacktrace \
            :app:testDebugUnitTest \
            --rerun \
            --tests "dev.tona.mobile.data.LiveServerWireIntegrationTest"
    )
fi

if [ "$run_ios" -eq 1 ]; then
    printf 'test-mobile-wire: running iOS SwiftPM live wire integration tests\n'
    (
        cd "$repo/mobile/ios"
        swift test --filter LiveServerWireIntegrationTests
    )
fi
