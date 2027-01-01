#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Build the Linux (x86-64, NVIDIA CUDA) release assets from a clean copy of HEAD (git archive) and write them flat into
# OUTDIR with a manifest part (manifest.json: the files of linux-x86_64-cuda only). The ROCm build (release-build.sh),
# macOS build (release-build-macos.sh) and Windows build (release-build-windows.sh) write their own parts;
# scripts/release-merge.sh joins them into one manifest that gets signed (docs/maintain/release.md).
#
#   scripts/release-build-linux-cuda.sh OUTDIR [--version X.Y.Z] [--seq N] [--expires-days D] [--changelog-file FILE]
#                                              [--work DIR] [--cuda-archs "80;86;89;120"]
#
# What it ships (flat asset names, docs/maintain/release.md):
#   linux-x86_64-cuda-tona-server       the server with the CUDA backend linked in (fatbinary for --cuda-archs)
#   linux-x86_64-cuda-tona              setup, control center, commands, agents and updater for linux-x86_64-cuda (universal linux-x86_64-tona ships from scripts/release-build.sh)
#   linux-x86_64-cuda-tona-app          local browser chat and notes app (Go static PIE)
#   linux-x86_64-cuda-tona-agent        always-on schedule and notification daemon (Go static PIE)
#   linux-x86_64-cuda-tona-parse        sandboxed document parser (Go PIE with cgo)
#   linux-x86_64-cuda-libpdfium.so      pinned native PDFium library placed next to tona-parse
#   linux-x86_64-cuda-tona-LICENSES.txt Tona, vendored code, PDFium, and the NVIDIA CUDA runtime notice
# No CUDA shared library ships: cudart_static is linked in (Attachment A of the NVIDIA CUDA Toolkit EULA), every matrix
# runs in our own CUDA GEMM kernels (no cuBLASLt dependency), and libcuda.so.1 comes from the user's NVIDIA driver.
set -euo pipefail
export LC_ALL=C TZ=UTC

die() { printf 'release-build-linux-cuda: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = Linux ] || die "this script builds on Linux"
repo=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 1 ] || die "usage: release-build-linux-cuda.sh OUTDIR [--version X.Y.Z] [--seq N] [--expires-days D] [--changelog-file FILE] [--work DIR] [--cuda-archs LIST]"
out=$1
shift
version="" seq=1 expires_days=180 changelog_file="" work="" cuda_archs="80;86;89;120"
while [ $# -gt 0 ]; do
    case $1 in
    --version) version=${2:?}; shift 2 ;;
    --seq) seq=${2:?}; shift 2 ;;
    --expires-days) expires_days=${2:?}; shift 2 ;;
    --changelog-file) changelog_file=${2:?}; shift 2 ;;
    --work) work=${2:?}; shift 2 ;;
    --cuda-archs) cuda_archs=${2:?}; shift 2 ;;
    *) die "unknown option $1" ;;
    esac
done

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

for tool in cmake ninja nvcc python3 sha256sum readelf tar curl; do
    command -v "$tool" >/dev/null || die "$tool is required but not on PATH"
done
[ -n "${OPENSSL_ROOT_DIR:-}" ] || die "OPENSSL_ROOT_DIR is not set (run scripts/ci-openssl-linux.sh PREFIX WORKDIR to build static OpenSSL 3)"
[ -f "$OPENSSL_ROOT_DIR/lib/libssl.a" ] || die "$OPENSSL_ROOT_DIR/lib/libssl.a missing (static OpenSSL 3 required)"
[ -f "$OPENSSL_ROOT_DIR/lib/libcrypto.a" ] || die "$OPENSSL_ROOT_DIR/lib/libcrypto.a missing (static OpenSSL 3 required)"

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

jobs=${TONA_JOBS:-$(nproc)}
cxx_flags=()
if [ -n "${CXX:-}" ]; then
    cxx_flags+=("-DCMAKE_CUDA_HOST_COMPILER=$CXX")
fi
echo "== Engine (TONA_RELEASE=ON, TONA_PORTABLE_X86=ON, TONA_BACKEND_CUDA=ON, archs=$cuda_archs, static OpenSSL, -j$jobs)"
cmake -S "$src/engine" -B "$engine_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DTONA_RELEASE=ON "-DTONA_VERSION=$version" -DTONA_PORTABLE_X86=ON -DTONA_BACKEND_CUDA=ON "-DTONA_CUDA_ARCHS=$cuda_archs" \
    -DTONA_MODEL=/nonexistent/model.gguf -DTONA_LLAMACPP_BUILD=/nonexistent \
    -DOPENSSL_ROOT_DIR="$OPENSSL_ROOT_DIR" -DOPENSSL_USE_STATIC_LIBS=TRUE \
    "${cxx_flags[@]}" >/dev/null
cmake --build "$engine_build" -j"$jobs" --target tona-server tona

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
    export CGO_CFLAGS="$CGO_CFLAGS -ffile-prefix-map=$src=. -ffile-prefix-map=$work=build"
    GOCACHE="$work/gocache" GOMODCACHE="$work/gomodcache" \
        "$src/scripts/go.sh" -C "$src/app/parse" build -modcacherw -trimpath -buildvcs=false -buildmode=pie -ldflags="$go_ldflags" \
        -o "$parse_bin" ./cmd/tona-parse
)

echo "== Assets into $out"
p=linux-x86_64-cuda
declare -a specs=()
declare -a binaries=()
add_program() { # SOURCE ASSET PATH
    install -m 0755 "$1" "$out/$2"
    specs+=("--file" "$2:${3:-bin/$2}:0755:$p")
    if [ "$(head -c4 "$1" | tail -c3)" = ELF ]; then binaries+=("$out/$2"); fi
}
add_program "$engine_build/tona-server" "$p-tona-server" bin/tona-server
add_program "$engine_build/tona" "$p-tona" bin/tona
# Static Go PIE (no glibc, so checked for PIE and RUNPATH rather than C++ glibc FORTIFY/CET symbols below)
for pair in "$app_bin:tona-app" "$agent_bin:tona-agent"; do
    bin_path=${pair%%:*}
    bin_name=${pair#*:}
    install -m 0755 "$bin_path" "$out/$p-$bin_name"
    specs+=("--file" "$p-$bin_name:bin/$bin_name:0755:$p")
    grep -q 'Type:[[:space:]]*DYN' < <(readelf -h "$out/$p-$bin_name") ||
        die "$bin_name is not a PIE"
    python3 "$src/scripts/release_needed.py" --runpath-only "$out/$p-$bin_name" ||
        die "$bin_name has a RUNPATH entry that is not relative to \$ORIGIN (see above)"
done
# Sandboxed PDF/document parser (Go PIE + cgo) and pinned PDFium shared library next to it in bin/
install -m 0755 "$parse_bin" "$out/$p-tona-parse"
specs+=("--file" "$p-tona-parse:bin/tona-parse:0755:$p")
grep -q 'Type:[[:space:]]*DYN' < <(readelf -h "$out/$p-tona-parse") ||
    die "tona-parse is not a PIE"
python3 "$src/scripts/release_needed.py" "$out/$p-tona-parse" libpdfium.so ||
    die "tona-parse needs an unshipped library or has a non-\$ORIGIN RUNPATH (see above)"
install -m 0644 "$pdfium_dir/lib/libpdfium.so" "$out/$p-libpdfium.so"
specs+=("--file" "$p-libpdfium.so:bin/libpdfium.so:0644:$p")
python3 "$src/scripts/release_needed.py" "$out/$p-libpdfium.so" libpdfium.so ||
    die "libpdfium.so needs an unshipped library or has a non-\$ORIGIN RUNPATH (see above)"

[ "${#binaries[@]}" -gt 0 ] || die "no compiled program among the release assets"
# tona links no CUDA archive and must carry the full CET property note; tona-server statically links NVIDIA's
# libcudart_static.a(cudart_static.o), which ships without .note.gnu.property (forcing -z ibt would crash on CET CPUs),
# so check_hardening.py waives only the ELF-wide CET note while still verifying PIE, full RELRO, NX, canary, FORTIFY,
# and endbr64 CET instrumentation across all Tona code.
python3 -I "$src/tools/check_hardening.py" "$out/$p-tona" ||
    die "tona is not hardened (see above)"
python3 -I "$src/tools/check_hardening.py" --allow-no-cet-note "$out/$p-tona-server" ||
    die "tona-server is not hardened (see above)"

# tona-server links cudart_static and tona links OpenSSL statically; only base-system libraries may appear in DT_NEEDED.
python3 "$src/scripts/release_needed.py" "$out/$p-tona-server" ||
    die "tona-server needs a library that the release does not ship (see above)"
python3 "$src/scripts/release_needed.py" "$out/$p-tona" ||
    die "tona needs an unshipped library or has a non-\$ORIGIN RUNPATH (see above)"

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
    printf '\n==== NVIDIA CUDA runtime ====\n\n'
    printf '%s\n' "Copyright (c) NVIDIA Corporation." \
        "tona-server links the CUDA runtime statically (libcudart_static.a), which Attachment A of the NVIDIA CUDA" \
        "Toolkit EULA lists as distributable: https://docs.nvidia.com/cuda/eula/index.html. No cuBLASLt library is" \
        "shipped or loaded. The NVIDIA driver on the system supplies libcuda.so.1."
} >"$out/$own"
chmod 0644 "$out/$own"
specs+=("--file" "$own:bin/tona-LICENSES.txt:0644:$p")

echo "== Manifest part and SHA256SUMS"
python3 -I "$repo/scripts/release_manifest.py" create --dir "$out" --output "$out/manifest.json" \
    --version "$version" --seq "$seq" --expires-days "$expires_days" --source-date-epoch "$SOURCE_DATE_EPOCH" \
    --commit "$commit" --changelog "$notes" "${specs[@]}"
sums=$(cd "$out" && find . -maxdepth 1 -type f ! -name manifest.json -printf '%f\n' | sort | xargs sha256sum)
printf '%s\n' "$sums" >"$out/SHA256SUMS"
echo "done: $(find "$out" -maxdepth 1 -type f | wc -l) files, version $version, commit $commit"
