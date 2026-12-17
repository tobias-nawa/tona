#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Independent rebuilder, run from cron on an x86_64 Linux server with git, podman (or docker) and minisign
# (docs/maintain/release.md#independent-rebuilder). For each of the newest release tags of the public repository that
# has no record in OUT yet, it rebuilds the tag with release-verify-build.sh --record and publishes
# OUT/<tag>.rebuild and OUT/<tag>.rebuild.minisig. It needs no GitHub login; serve OUT read-only over HTTPS.
#
#   scripts/release-rebuilder.sh --clone DIR --out DIR --key FILE [--work DIR] [--newest N] [--since TAG]
#
# --clone  a clone of the public repository that this script owns (it checks out tags and cleans it)
# --out    directory for the records; serve only the records, not OUT/.partial
# --key    minisign secret key of this rebuilder, created with minisign -G -W (no password, readable only by this user)
# --work   build directory, emptied before each tag (default /var/tmp/tona-rebuilder, about 20 GB); never inside OUT,
#          which is served
# --newest how many of the newest tags to look at (default 3)
# --since  ignore tags older than TAG, an existing tag (for example the first one this rebuilder should record)
# A failed tag is tried again once a day, not on every run: each try downloads the toolchain and keeps the CPU busy.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
source "$here/release-common.sh"

clone="" out="" key="" work=/var/tmp/tona-rebuilder newest=3 since=""
while [ $# -gt 0 ]; do
    case $1 in
    --clone) clone=${2:?}; shift 2 ;;
    --out) out=${2:?}; shift 2 ;;
    --key) key=${2:?}; shift 2 ;;
    --work) work=${2:?}; shift 2 ;;
    --newest) newest=${2:?}; shift 2 ;;
    --since) since=${2:?}; check_tag "$since"; shift 2 ;;
    *) die "unknown option $1" ;;
    esac
done
[ -n "$clone" ] && [ -n "$out" ] && [ -n "$key" ] || die "usage: release-rebuilder.sh --clone DIR --out DIR --key FILE"
[[ $newest =~ ^[1-9][0-9]*$ ]] || die "--newest must be a positive integer"
need git flock minisign python3
[ -d "$clone/.git" ] || git clone -q "https://github.com/$TONA_RELEASE_REPO.git" "$clone"
mkdir -p "$out/.partial"

# One run at a time: a rebuild takes longer than a short cron interval
exec 9>"$out/.partial/lock"
flock -n 9 || exit 0

# Files the build container created belong to subordinate UIDs under rootless podman; only its user namespace can
# delete them
wipe() {
    if command -v podman >/dev/null 2>&1; then podman unshare rm -rf -- "$1"; else rm -rf -- "$1"; fi
}

git -C "$clone" fetch -q --force --tags --prune --prune-tags origin
# versionsort.suffix sorts v1.0.0-rc.3 before v1.0.0
tags=$(git -c versionsort.suffix=-rc -C "$clone" tag -l 'v*' --sort=version:refname |
    grep -E '^v[0-9]+\.[0-9]+\.[0-9]+(-rc\.[1-9][0-9]*)?$' |
    awk -v since="$since" 'since == "" || $0 == since { take = 1 } take' | tail -n "$newest") || true
for tag in $tags; do
    [ -f "$out/$tag.rebuild" ] && continue
    failed=$out/.partial/$tag.failed
    if [ -f "$failed" ] && [ $(($(date +%s) - $(cat "$failed"))) -lt 86400 ]; then
        echo "skipped $tag: it failed less than a day ago"
        continue
    fi
    echo "== $tag"
    git -C "$clone" checkout -q --force --detach "refs/tags/$tag"
    git -C "$clone" clean -q -ffdx
    partial=$out/.partial/$tag.rebuild
    rm -f "$partial" "$partial.minisig"
    # A fresh directory per tag: the container could write to the last one, including the toolchain it mounts
    wipe "$work"
    # The verify script of this trusted checkout runs on the host; the tag's own code runs only inside the container
    if "$here/release-verify-build.sh" "$tag" --src "$clone" --work "$work" --record "$partial" --record-key "$key"; then
        mv "$partial.minisig" "$out/$tag.rebuild.minisig"
        mv "$partial" "$out/$tag.rebuild"
        rm -f "$failed"
    else
        date +%s >"$failed"
        echo "rebuild of $tag failed; it is tried again in a day" >&2
    fi
done
