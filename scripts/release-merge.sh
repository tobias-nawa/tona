#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Join the outputs of the per-platform release builds (release-build.sh, release-build-macos.sh) into one asset
# directory with one manifest.json and one SHA256SUMS. The release workflow runs this in a job without write rights;
# release-sign.sh later reseals this manifest and signs it (docs/maintain/release.md).
#
#   scripts/release-merge.sh OUTDIR [--extra-dir DIR]... BUILD_DIR BUILD_DIR...
#
# Each BUILD_DIR holds the assets of one platform, its SHA256SUMS and its manifest.json (the files of that platform).
# The manifests must agree on version, seq, commit, notes and the other header fields (release_manifest.py merge).
# Optional --extra-dir directories hold standalone release assets (such as the Android APK) that are hashed in
# SHA256SUMS, included in the SPDX SBOM, and attested without altering the desktop updater manifest.json.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)

die() { printf 'release-merge: %s\n' "$*" >&2; exit 1; }

usage="usage: release-merge.sh OUTDIR [--extra-dir DIR]... BUILD_DIR BUILD_DIR..."
[ $# -ge 3 ] || die "$usage"
out=$1
shift
extra_dirs=()
build_dirs=()
while [ $# -gt 0 ]; do
    case $1 in
    --extra-dir)
        [ $# -ge 2 ] || die "--extra-dir requires a directory"
        extra_dirs+=("$2")
        shift 2
        ;;
    --) shift; build_dirs+=("$@"); break ;;
    -*) die "unknown option $1" ;;
    *) build_dirs+=("$1"); shift ;;
    esac
done
[ "${#build_dirs[@]}" -ge 2 ] || die "$usage"
mkdir -p "$out"
[ -z "$(ls -A "$out")" ] || die "$out is not empty"
manifests=()
for dir in "${build_dirs[@]}"; do
    [ -f "$dir/manifest.json" ] || die "$dir/manifest.json missing"
    manifests+=(--manifest "$dir/manifest.json")
    while IFS= read -r -d '' file; do
        name=$(basename "$file")
        case $name in manifest.json | SHA256SUMS) continue ;; esac
        [ ! -e "$out/$name" ] || die "asset $name exists in two builds"
        cp -p "$file" "$out/$name"
    done < <(find "$dir" -maxdepth 1 -type f -print0)
done
for dir in "${extra_dirs[@]}"; do
    [ -d "$dir" ] || die "extra asset directory $dir missing"
    copied=0
    while IFS= read -r -d '' file; do
        name=$(basename "$file")
        case $name in manifest.json | SHA256SUMS) continue ;; esac
        [ ! -e "$out/$name" ] || die "asset $name exists in two builds"
        cp -p "$file" "$out/$name"
        copied=$((copied + 1))
    done < <(find "$dir" -maxdepth 1 -type f -print0)
    [ "$copied" -ge 1 ] || die "extra asset directory $dir contains no assets"
done
# Bootstrap install scripts shipped alongside the signed release assets (hashed in SHA256SUMS and attested).
install -m 0644 "$here/install.sh" "$out/install.sh"
install -m 0644 "$here/install.ps1" "$out/install.ps1"
python3 -I "$here/release_manifest.py" merge --output "$out/manifest.json" "${manifests[@]}"
python3 -I "$here/release_sbom.py" --manifest "$out/manifest.json" --repo-root "$here/.." --assets-dir "$out" --output "$out/tona-sbom.spdx.json"
# computed before the file exists, so that it does not list itself
# No find -printf: BSD find on macOS has none
sums=$(cd "$out" && find . -maxdepth 1 -type f ! -name manifest.json | sed 's|^\./||' | sort | xargs sha256sum)
printf '%s\n' "$sums" >"$out/SHA256SUMS"
echo "merged: $(find "$out" -maxdepth 1 -type f | wc -l) files in $out"
