#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Maintainer, required before release-sign.sh: rebuild a tag on this machine via scripts/release-build.sh (producing
# linux-x86_64-hip assets and the universal Linux bootstrap linux-x86_64-tona) and compare their SHA-256 digests with
# the draft release. linux-x86_64-cuda, macOS, and Windows assets are verified via GitHub build attestation in
# release-sign.sh. A difference means the CI build and this build disagree: do not sign.
# On success it writes the proof file (tag, commit, SHA-256 of the draft's SHA256SUMS) that release-sign.sh checks; on a
# difference it removes a stale proof of this tag.
#
#   scripts/release-verify-build.sh vX.Y.Z [--work DIR] [--local DIR] [--host] [--record FILE --record-key KEY]
#
# By default, rebuilds inside the same pinned Ubuntu 24.04 container as .github/workflows/release.yml (via podman or
# docker) so the compiler and glibc match CI bit-for-bit on any Linux host. Pass --host (or --local for tests) to run
# scripts/release-build.sh directly on the host instead.
# --work   directory for the draft download and the local build (default: a new one in /var/tmp, not /tmp = RAM)
# --local  skip the download: compare with the release-build.sh output in DIR (for tests; implies --host)
# --host   run release-build.sh directly on the host instead of the pinned Ubuntu 24.04 container
# --record independent rebuilder (docs/maintain/release.md#independent-rebuilder): no draft, no GitHub login; write the
#          rebuilt SHA256SUMS with tag and commit to FILE and sign it with the minisign key KEY (FILE.minisig).
#          release-sign.sh --rebuild-record accepts it in place of a local proof when KEY's public key is in
#          release/rebuilders/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
# shellcheck disable=SC1091
source "$here/release-common.sh"

# Must match the `container:` image of job `build` in .github/workflows/release.yml.
RELEASE_CONTAINER="docker.io/library/ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391"

[ $# -ge 1 ] || die "usage: release-verify-build.sh vX.Y.Z [--work DIR] [--local DIR] [--host] [--record FILE --record-key KEY]"
tag=$1
shift
check_tag "$tag"
work="" reference="" use_host=0 record="" record_key=""
while [ $# -gt 0 ]; do
    case $1 in
    --work) work=${2:?}; shift 2 ;;
    --local) reference=${2:?}; use_host=1; shift 2 ;;
    --host) use_host=1; shift ;;
    --record) record=${2:?}; shift 2 ;;
    --record-key) record_key=${2:?}; shift 2 ;;
    *) die "unknown option $1" ;;
    esac
done
need git sha256sum diff
[ -z "$record" ] || { [ -n "$record_key" ] && [ -z "$reference" ]; } || die "--record needs --record-key and no --local"
[ -z "$record_key" ] || [ -n "$record" ] || die "--record-key needs --record"
if [ -n "$record" ]; then
    need minisign
    [ -f "$record_key" ] || die "record key $record_key not found"
else
    proof=$(proof_file "$tag")
    rm -f "$proof"
    [ -n "$reference" ] || need gh
fi

head_commit=$(git -C "$repo" rev-parse HEAD)
tag_commit=$(git -C "$repo" rev-parse -q --verify "refs/tags/$tag^{commit}") || die "tag $tag is not in this clone (git fetch --tags)"
[ "$head_commit" = "$tag_commit" ] || die "HEAD is $head_commit, the tag is $tag_commit: git checkout $tag first"

work=${work:-$(mktemp -d /var/tmp/tona-release-verify.XXXXXX)}
mkdir -p "$work"
if [ -z "$reference" ] && [ -z "$record" ]; then
    reference=$work/draft
    echo "== Download the draft $tag from $TONA_RELEASE_REPO"
    gh release download "$tag" -R "$TONA_RELEASE_REPO" --dir "$reference"
fi

if [ "$use_host" -eq 1 ]; then
    echo "== Local build (host)"
    TONA_JOBS=${TONA_JOBS:-4} "$here/release-build.sh" "$work/local" --version "${tag#v}" --work "$work/scratch" >"$work/build.log" ||
        { tail -20 "$work/build.log" >&2; die "local build failed, log: $work/build.log"; }
else
    runtime=""
    runtime_opts=()
    if command -v podman >/dev/null 2>&1; then
        runtime=podman
        # Disable container SELinux labeling so rootless podman can read /src:ro without relabeling host files.
        runtime_opts=(--security-opt label=disable)
    elif command -v docker >/dev/null 2>&1; then
        runtime=docker
    else
        die "podman or docker is required to rebuild in $RELEASE_CONTAINER (or pass --host on Ubuntu 24.04)"
    fi
    mkdir -p "$work/rocm-10.1" "$repo/work/rocm-10.1"
    echo "== Local build ($runtime: $RELEASE_CONTAINER)"
    # shellcheck disable=SC2016  # TAG_VERSION expands inside the container
    "$runtime" run --rm "${runtime_opts[@]}" \
        -v "$repo:/src:ro" \
        -v "$work:/work" \
        -v "$work/rocm-10.1:/src/work/rocm-10.1" \
        -e DEBIAN_FRONTEND=noninteractive \
        -e "TONA_JOBS=${TONA_JOBS:-4}" \
        -e "TAG_VERSION=${tag#v}" \
        "$RELEASE_CONTAINER" \
        bash -euo pipefail -c '
            apt-get update -qq
            apt-get install -y -qq --no-install-recommends ca-certificates curl g++-14 gcc-14 cmake ninja-build git python3 python3-venv python3-pip perl make gawk findutils tar diffutils binutils >/dev/null
            if [ ! -x /src/work/rocm-10.1/bin/hipconfig ]; then
                python3 -m venv /src/work/rocm-10.1
                /src/work/rocm-10.1/bin/pip install --quiet --no-cache-dir --require-hashes -r /src/toolchain/rocm-10.1.lock
            fi
            git config --global --add safe.directory /src
            SOURCE_DATE_EPOCH=$(git -C /src log -1 --format=%ct HEAD)
            export SOURCE_DATE_EPOCH
            rm -rf /var/tmp/tona-openssl /var/tmp/tona-openssl-build
            CC=gcc-14 /src/scripts/ci-openssl-linux.sh /var/tmp/tona-openssl /var/tmp/tona-openssl-build
            OPENSSL_ROOT_DIR=/var/tmp/tona-openssl CC=gcc-14 CXX=g++-14 /src/scripts/release-build.sh /work/local --version "$TAG_VERSION" --work /work/scratch
        ' >"$work/build.log" 2>&1 ||
        { tail -20 "$work/build.log" >&2; die "container build failed, log: $work/build.log"; }
fi

if [ -n "$record" ]; then
    echo "== Signed rebuild record"
    { printf 'tona-rebuild 1\ntag=%s\ncommit=%s\n' "$tag" "$tag_commit"; cat "$work/local/SHA256SUMS"; } >"$record"
    rm -f "$record.minisig"
    minisign -S -s "$record_key" -m "$record" -x "$record.minisig" -t "tona-rebuild tag=$tag commit=$tag_commit" >/dev/null
    echo "record written: $record (and $record.minisig)"
    exit 0
fi

echo "== Compare SHA256SUMS"
# Reproduces linux-x86_64-hip assets and the universal Linux bootstrap linux-x86_64-tona locally.
# The draft also holds linux-x86_64-cuda, macOS, and Windows assets, built on runners whose OS packages are not pinned
# by container digest: those are verified via GitHub build attestation in release-sign.sh. Everything this build
# produces must match the draft exactly.
missing=$(sort "$work/local/SHA256SUMS" | comm -23 - <(sort "$reference/SHA256SUMS")) || true
if [ -z "$missing" ]; then
    echo "identical: all $(wc -l <"$work/local/SHA256SUMS") assets built here match the draft"
    other=$(comm -13 <(awk '{print $2}' "$work/local/SHA256SUMS" | sort) <(awk '{print $2}' "$reference/SHA256SUMS" | sort))
    [ -z "$other" ] || printf 'not rebuilt here (linux-x86_64-cuda, macOS, Windows, or merged metadata; attestation only):\n%s\n' "$other"
else
    printf '%s\n' "$missing" >&2
    die "the local build differs from the draft (lines above exist only locally); do not sign"
fi
mkdir -p "$(dirname "$proof")"
printf 'tag=%s\ncommit=%s\nsha256sums=%s\n' "$tag" "$tag_commit" "$(sha256sum <"$reference/SHA256SUMS" | awk '{print $1}')" >"$proof"
echo "proof written: $proof"
