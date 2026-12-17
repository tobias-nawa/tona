#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Build the macOS (Apple silicon) release assets from a clean copy of HEAD (git archive) and write them flat into
# OUTDIR with a manifest part (manifest.json: the files of macos-arm64 only). The Linux build (release-build.sh) writes
# its own part; scripts/release-merge.sh joins both into the manifest that gets signed (docs/maintain/release.md).
# The same script runs in CI (.github/workflows/release.yml, GitHub-hosted macOS runner) and on a Mac.
#
#   scripts/release-build-macos.sh OUTDIR [--version X.Y.Z] [--seq N] [--expires-days D] [--changelog-file FILE] [--work DIR]
#                                  [--allow-newer-deps]
#
# Options as in release-build.sh. --allow-newer-deps: a dry run on a Mac newer than macOS 15, whose Homebrew OpenSSL
# is built for that newer macOS; the programs then do not start on macOS 15 and must never be released. Needs Xcode or
# the Command Line Tools, the Metal toolchain (xcodebuild -downloadComponent MetalToolchain), cmake, ninja, python3,
# and Homebrew's openssl@3.
#
# What it ships (flat asset names, docs/maintain/release.md):
#   tona-server, tona.metallib   the server with the Metal backend linked in, and its kernel library next to it
#   tona                         setup, control center, commands, agents and updater in one program; OpenSSL is
#                                linked statically (the Mac has no OpenSSL to rely on)
#   tona-app                     local browser chat and notes app (Go static PIE)
#   tona-agent                   always-on schedule and notification daemon (Go static PIE)
#   tona-parse                   sandboxed document parser (Go PIE with cgo and pinned PDFium)
#   libpdfium.dylib              pinned native PDFium library placed next to tona-parse (install name @loader_path)
#   Assets.car                   compiled macOS asset catalog (Light/Dark AppIcon appearances for ~/Applications/tona.app)
#   LICENSES.txt                 Tona, vendored code, PDFium, and OpenSSL
# The updater inside `tona` runs on macOS as on Linux (docs/use/update.md). Not reproducible bit for bit: the Homebrew packages are not
# pinned (docs/maintain/release.md), so the attestation of the CI build is the proof for these assets, not a local rebuild.
set -euo pipefail
export LC_ALL=C TZ=UTC

die() { printf 'release-build-macos: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || die "this script builds on a Mac with Apple silicon"
repo=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 1 ] || die "usage: release-build-macos.sh OUTDIR [--version X.Y.Z] [--seq N] [--expires-days D] [--changelog-file FILE] [--work DIR]"
out=$1
shift
version="" seq=1 expires_days=180 changelog_file="" work="" allow_newer=0
while [ $# -gt 0 ]; do
    case $1 in
    --version) version=${2:?}; shift 2 ;;
    --seq) seq=${2:?}; shift 2 ;;
    --expires-days) expires_days=${2:?}; shift 2 ;;
    --changelog-file) changelog_file=${2:?}; shift 2 ;;
    --work) work=${2:?}; shift 2 ;;
    --allow-newer-deps) allow_newer=1; shift ;;
    *) die "unknown option $1" ;;
    esac
done

if [ "${TONA_REQUIRE_SIGNING:-0}" = 1 ] && [ -z "${APPLE_SIGNING_IDENTITY:-}" ]; then
    die "TONA_REQUIRE_SIGNING=1 requires APPLE_SIGNING_IDENTITY (refusing ad-hoc fallback)"
fi

cd "$repo"
git rev-parse --verify -q HEAD >/dev/null || die "not a git checkout"
commit=$(git rev-parse HEAD)
if [ -z "$version" ]; then
    tag=$(git describe --tags --exact-match HEAD 2>/dev/null) || die "HEAD has no tag; pass --version"
    version=${tag#v}
fi
if [ -n "$changelog_file" ]; then
    notes=$(python3 -I "$repo/scripts/release_notes.py" "$version" --file "$changelog_file") || exit 1
else
    notes=$(git show HEAD:CHANGELOG.md | python3 -I "$repo/scripts/release_notes.py" "$version" --file -) || exit 1
fi
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct HEAD)
export SOURCE_DATE_EPOCH
export ZERO_AR_DATE=1

for tool in cmake ninja xcrun codesign otool install_name_tool shasum curl; do
    command -v "$tool" >/dev/null || die "$tool is required but not installed"
done
brew_prefix=$(brew --prefix 2>/dev/null || echo /opt/homebrew)
openssl_root=$brew_prefix/opt/openssl@3
[ -f "$openssl_root/lib/libssl.a" ] || die "$openssl_root/lib/libssl.a missing: brew install openssl@3"

# macOS 15 is what the Metal kernels (MSL 3.2) need and what the release promises (docs/use/macos.md). OpenSSL is
# linked statically from Homebrew, whose bottles are built for the Mac they are installed on: on a newer Mac they need
# that newer macOS, and tona would not start on macOS 15.
min_macos=15.0
built_for() { # the newest macOS any object of FILE was built for
    otool -l "$1" 2>/dev/null | awk '/LC_BUILD_VERSION/ {f = 1} f && $1 == "minos" {print $2; f = 0}' |
        sort -t. -k1,1n -k2,2n | tail -1
}
for dep in "$openssl_root/lib/libssl.a" "$openssl_root/lib/libcrypto.a"; do
    v=$(built_for "$dep")
    [ -n "$v" ] || die "cannot read the macOS version $dep was built for"
    if [ "${v%%.*}" -gt "${min_macos%%.*}" ]; then
        [ "$allow_newer" = 1 ] || die "$dep is built for macOS $v, newer than $min_macos: build on macOS $min_macos (the CI runner), or --allow-newer-deps for a dry run that is never released"
        printf 'release-build-macos: WARNING %s is built for macOS %s; these files do not run on macOS %s\n' "$dep" "$v" "$min_macos" >&2
    fi
done

mkdir -p "$out"
out=$(cd "$out" && pwd)
[ -z "$(ls -A "$out")" ] || die "$out is not empty"
work=${work:-$out.work}
[ ! -e "$work" ] || die "$work exists; remove it or pass another --work"
mkdir -p "$work"
work=$(cd "$work" && pwd)
src=$work/src engine_build=$work/engine
mkdir -p "$src"
if [ "${TONA_KEEP_WORK:-0}" != 1 ]; then trap 'chmod -R u+w "$work/gomodcache" 2>/dev/null || true; rm -rf "$work"' EXIT; fi

echo "== Source: git archive $commit"
git archive --format=tar HEAD | tar -x -C "$src"

jobs=${TONA_JOBS:-$(sysctl -n hw.ncpu)}
# No absolute paths in the programs; macOS 15 is what the Metal kernels (MSL 3.2) need (docs/use/macos.md)
flags="-ffile-prefix-map=$src=. -ffile-prefix-map=$work=build -Wdate-time"
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_OSX_DEPLOYMENT_TARGET=$min_macos" "-DCMAKE_CXX_FLAGS=$flags"
    "-DCMAKE_OBJCXX_FLAGS=$flags")

echo "== Engine (TONA_RELEASE=ON, Metal backend, -j$jobs)"
cmake -S "$src/engine" -B "$engine_build" "${common[@]}" -DTONA_RELEASE=ON "-DTONA_VERSION=$version" -DTONA_BACKEND_METAL=ON -DTONA_MODEL=/nonexistent/model.gguf \
    -DTONA_LLAMACPP_BUILD=/nonexistent -DOPENSSL_ROOT_DIR="$openssl_root" -DOPENSSL_USE_STATIC_LIBS=TRUE >/dev/null
cmake --build "$engine_build" -j"$jobs" --target tona-server tona tona_metallib

app_bin=$work/tona-app
agent_bin=$work/tona-agent
# -buildid= keeps the Go build ID out of the binary: with cgo it hashes CGO_CFLAGS, whose include and
# -ffile-prefix-map paths are absolute and differ between the CI and a local rebuild (release-verify-build.sh).
go_ldflags="-s -w -buildid= -X main.version=$version -X main.commit=${commit:0:12}"
echo "== tona-app and tona-agent (Go static PIE, CGO_ENABLED=0)"
CGO_ENABLED=0 GOCACHE="$work/gocache" GOMODCACHE="$work/gomodcache" \
    "$src/scripts/go.sh" -C "$src/app" build -modcacherw -trimpath -buildvcs=false -buildmode=pie -ldflags="$go_ldflags" \
    -o "$app_bin" ./cmd/tona-app
CGO_ENABLED=0 GOCACHE="$work/gocache" GOMODCACHE="$work/gomodcache" \
    "$src/scripts/go.sh" -C "$src/app" build -modcacherw -trimpath -buildvcs=false -buildmode=pie -ldflags="$go_ldflags" \
    -o "$agent_bin" ./cmd/tona-agent

parse_bin=$work/tona-parse
pdfium_dir=$("$src/scripts/pdfium.sh")
echo "== tona-parse (Go PIE with cgo and pinned PDFium)"
(
    eval "$("$src/scripts/pdfium.sh" env)"
    # Keep build paths out of the release binary; install_name_tool below points libpdfium.dylib at @loader_path.
    export CGO_CFLAGS="$CGO_CFLAGS -mmacosx-version-min=$min_macos -ffile-prefix-map=$src=. -ffile-prefix-map=$work=build"
    export CGO_LDFLAGS="-L$pdfium_dir/lib -lpdfium -mmacosx-version-min=$min_macos"
    GOCACHE="$work/gocache" GOMODCACHE="$work/gomodcache" \
        "$src/scripts/go.sh" -C "$src/app/parse" build -modcacherw -trimpath -buildvcs=false -buildmode=pie -ldflags="$go_ldflags" \
        -o "$parse_bin" ./cmd/tona-parse
)

xcassets=$work/Assets.xcassets
compiled_assets=$work/compiled-assets
mkdir -p "$compiled_assets"
echo "== AppIcon Assets.car (macOS 15+ Light/Dark auto-switch icon)"
python3 -I "$src/tools/gen_app_icons.py" --appiconset "$xcassets/AppIcon.appiconset"
xcrun actool "$xcassets" \
    --compile "$compiled_assets" \
    --app-icon AppIcon \
    --minimum-deployment-target 14.0 \
    --platform macosx \
    --target-device mac \
    --output-partial-info-plist "$work/assetcatalog_generated_info.plist"
[ -s "$compiled_assets/Assets.car" ] || die "actool did not produce Assets.car"

echo "== Assets into $out"
p=macos-arm64
declare -a specs=()
add_file() { # SOURCE ASSET PATH MODE
    install -m "$4" "$1" "$out/$2"
    specs+=("--file" "$2:$3:$4:macos-arm64")
}
add_file "$engine_build/tona-server" $p-tona-server bin/tona-server 0755
add_file "$engine_build/tona.metallib" $p-tona.metallib bin/tona.metallib 0644
add_file "$engine_build/tona" $p-tona bin/tona 0755
add_file "$app_bin" $p-tona-app bin/tona-app 0755
add_file "$agent_bin" $p-tona-agent bin/tona-agent 0755
add_file "$parse_bin" $p-tona-parse bin/tona-parse 0755
add_file "$pdfium_dir/lib/libpdfium.dylib" $p-libpdfium.dylib bin/libpdfium.dylib 0644
add_file "$compiled_assets/Assets.car" $p-Assets.car bin/Assets.car 0644

# tona-parse finds libpdfium next to itself. The install name is rewritten, then all Mach-O files are signed again:
# an arm64 program without a valid signature is killed by the kernel, and install_name_tool invalidates it.
pdfium_ref=$(otool -L "$out/$p-tona-parse" | awk '/libpdfium\.dylib/ {print $1}')
[ -n "$pdfium_ref" ] || die "tona-parse does not link libpdfium.dylib"
chmod u+w "$out/$p-tona-parse" "$out/$p-libpdfium.dylib"
install_name_tool -id @loader_path/libpdfium.dylib "$out/$p-libpdfium.dylib"
install_name_tool -change "$pdfium_ref" @loader_path/libpdfium.dylib "$out/$p-tona-parse"
chmod 0755 "$out/$p-tona-parse"
chmod 0644 "$out/$p-libpdfium.dylib"
if [ -n "${APPLE_SIGNING_IDENTITY:-}" ]; then
    codesign --force --timestamp --options runtime --sign "$APPLE_SIGNING_IDENTITY" \
        "$out/$p-libpdfium.dylib" "$out/$p-tona-server" "$out/$p-tona" "$out/$p-tona-app" "$out/$p-tona-agent" "$out/$p-tona-parse"
elif [ "${TONA_REQUIRE_SIGNING:-0}" = 1 ]; then
    die "TONA_REQUIRE_SIGNING=1 requires APPLE_SIGNING_IDENTITY (refusing ad-hoc fallback)"
else
    codesign --force --sign - "$out/$p-libpdfium.dylib" "$out/$p-tona-server" "$out/$p-tona-app" "$out/$p-tona-agent" "$out/$p-tona-parse"
fi

# A program may depend on the system only: /usr/lib, /System, and what this release ships next to it. A Homebrew path
# would start on this Mac and fail on every other (the equivalent of scripts/release_needed.py)
for f in tona-server tona tona-app tona-agent tona-parse libpdfium.dylib; do
    refs=$(otool -L "$out/$p-$f" | tail -n +2 | awk '{print $1}' | grep -v -e '^/usr/lib/' -e '^/System/' -e '^@loader_path/' || true)
    [ -z "$refs" ] || die "$f depends on files outside the system: $refs"
done
if [ -n "${APPLE_SIGNING_IDENTITY:-}" ]; then
    # Require Tona's official Apple Developer ID Application certificate anchored to Apple's root CA (matches scripts/install.sh).
    req='anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[field.1.2.840.113635.100.6.1.13] and certificate leaf[subject.O] = "Tobias Nawa"'
    # A leading "=" marks requirement text; without it codesign opens "$req" as a file path (codesign(1)).
    codesign --verify --strict -R "=$req" \
        "$out/$p-tona-server" "$out/$p-libpdfium.dylib" "$out/$p-tona" "$out/$p-tona-app" "$out/$p-tona-agent" "$out/$p-tona-parse"
else
    codesign --verify --strict \
        "$out/$p-tona-server" "$out/$p-libpdfium.dylib" "$out/$p-tona" "$out/$p-tona-app" "$out/$p-tona-agent" "$out/$p-tona-parse"
fi

own=$p-tona-LICENSES.txt
{
    printf '==== LICENSE (Tona) ====\n\n'
    cat "$src/LICENSE"
    for f in \
        "$src"/engine/third_party/LICENSE-* \
        "$src"/app/web/fonts/OFL-*.txt \
        "$src/release/licenses/go-app-LICENSES.txt" \
        "$src/release/licenses/pdfium-LICENSES.txt"; do
        printf '\n==== %s ====\n\n' "${f#"$src"/}"
        cat "$f"
    done
    printf '\n==== OpenSSL 3 (statically linked into tona): release/licenses/openssl-LICENSE.txt ====\n\n'
    cat "$src/release/licenses/openssl-LICENSE.txt"
} >"$out/$own"
chmod 0644 "$out/$own"
specs+=("--file" "$own:bin/tona-LICENSES.txt:0644:macos-arm64")

echo "== Manifest part and SHA256SUMS"
python3 -I "$repo/scripts/release_manifest.py" create --dir "$out" --output "$out/manifest.json" \
    --version "$version" --seq "$seq" --expires-days "$expires_days" --source-date-epoch "$SOURCE_DATE_EPOCH" \
    --commit "$commit" --changelog "$notes" "${specs[@]}"
# computed before the file exists, so that it does not list itself (as release-merge.sh does)
sums=$(cd "$out" && find . -maxdepth 1 -type f ! -name manifest.json -exec basename {} \; | sort | xargs shasum -a 256)
printf '%s\n' "$sums" >"$out/SHA256SUMS"
echo "done: $(find "$out" -maxdepth 1 -type f | wc -l | tr -d ' ') files, version $version, commit $commit"
