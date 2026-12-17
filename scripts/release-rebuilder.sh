#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Independent rebuilder, run from cron on an x86_64 Linux server with git, podman (or docker) and minisign
# (docs/maintain/release.md#independent-rebuilder). For each of the newest release tags of the public repository that
# has no record in OUT yet, it rebuilds the tag with release-verify-build.sh --record and publishes
# OUT/<tag>.rebuild and OUT/<tag>.rebuild.minisig. It needs no GitHub login; serve OUT read-only over HTTPS.
#
#   scripts/release-rebuilder.sh --clone DIR --out DIR --key FILE [--work DIR] [--newest N]
#
# --clone  a clone of the public repository that this script owns (it checks out tags and cleans it)
# --out    directory for the records
# --key    minisign secret key of this rebuilder, created with minisign -G -W (no password, readable only by this user)
# --work   build directory, kept between runs for the hash-pinned toolchain (default /var/tmp/tona-rebuilder, about
#          20 GB); never inside OUT, which is served
# --newest how many of the newest tags to look at (default 3)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
source "$here/release-common.sh"

clone="" out="" key="" work=/var/tmp/tona-rebuilder newest=3
while [ $# -gt 0 ]; do
    case $1 in
    --clone) clone=${2:?}; shift 2 ;;
    --out) out=${2:?}; shift 2 ;;
    --key) key=${2:?}; shift 2 ;;
    --work) work=${2:?}; shift 2 ;;
    --newest) newest=${2:?}; shift 2 ;;
    *) die "unknown option $1" ;;
    esac
done
[ -n "$clone" ] && [ -n "$out" ] && [ -n "$key" ] || die "usage: release-rebuilder.sh --clone DIR --out DIR --key FILE"
[[ $newest =~ ^[1-9][0-9]*$ ]] || die "--newest must be a positive integer"
need git flock minisign
[ -d "$clone/.git" ] || git clone -q "https://github.com/$TONA_RELEASE_REPO.git" "$clone"
mkdir -p "$out/.partial"

# One run at a time: a rebuild takes longer than a short cron interval
exec 9>"$out/.partial/lock"
flock -n 9 || exit 0

git -C "$clone" fetch -q --force --tags --prune --prune-tags origin
tags=$(git -C "$clone" tag -l 'v*' --sort=-version:refname |
    grep -E '^v[0-9]+\.[0-9]+\.[0-9]+(-rc\.[1-9][0-9]*)?$' | head -n "$newest") || true
for tag in $tags; do
    [ -f "$out/$tag.rebuild" ] && continue
    echo "== $tag"
    git -C "$clone" checkout -q --force --detach "refs/tags/$tag"
    # Keep the hash-pinned toolchain in work/rocm-10.1, drop everything else from earlier builds
    git -C "$clone" clean -q -ffdx -e /work/rocm-10.1/
    partial=$out/.partial/$tag.rebuild
    rm -f "$partial" "$partial.minisig"
    # The previous build's output goes; the toolchain in $work/rocm-10.1 stays
    rm -rf "$work/local" "$work/scratch"
    if "$clone/scripts/release-verify-build.sh" "$tag" --work "$work" --record "$partial" --record-key "$key"; then
        mv "$partial.minisig" "$out/$tag.rebuild.minisig"
        mv "$partial" "$out/$tag.rebuild"
    else
        echo "rebuild of $tag failed; it is tried again on the next run" >&2
    fi
done
