#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Build the Windows release assets from a clean copy of HEAD (git archive) and write them flat into OUTDIR with a
# manifest part (manifest.json) for windows-x86_64 (CPU backend), windows-x86_64-cuda (CUDA fatbinary), or both. The
# Linux build (release-build.sh) and the macOS build (release-build-macos.sh) write their own parts; scripts/release-merge.sh
# joins them into the manifest that gets signed (docs/maintain/release.md). Runs in Git Bash, as the other scripts do on
# Windows (docs/use/windows.md), in CI (.github/workflows/release.yml) and on a Windows machine.
#
#   scripts/release-build-windows.sh OUTDIR [--variant both|cpu|cuda] [--version X.Y.Z] [--seq N]
#                                    [--expires-days D] [--changelog-file FILE] [--work DIR] [--cuda-archs "80;86;89;120"]
#
# Options as in release-build.sh. Needs, on PATH, from a Visual Studio x64 environment (vcvars64): cl, dumpbin, cmake, ninja;
# nvcc of the CUDA Toolkit (CUDA_PATH) for the cuda/both variants; OpenSSL 3 as static /MT libraries (OPENSSL_ROOT_DIR;
# scripts/ci-openssl-windows.sh builds them from the pinned tarball); python3, git.
#
# What each platform ships (flat asset names, docs/maintain/release.md):
#   <platform>-tona-server.exe   the server (CPU backend for windows-x86_64; CUDA fatbinary for windows-x86_64-cuda)
#   <platform>-tona.exe          setup, control centre, commands, agents and updater in one program
#   <platform>-tona-app.exe      local browser chat and notes app (Go static PIE)
#   <platform>-tona-agent.exe    always-on schedule and notification daemon (Go static PIE)
#   <platform>-tona-LICENSES.txt Tona, vendored code, PDFium, transcribe.cpp, OpenSSL, CUDA runtime (CUDA variant) and MSVC runtime note
# No DLL ships (tona-parse + PDFium are Linux-only today; libtranscribe is optional and fetched on demand). The C runtime (/MT), the CUDA runtime (cudart_static) and OpenSSL are linked in. What the programs still
# import is checked with dumpbin and scripts/release_imports.py: Windows system DLLs, nvcuda.dll (the display driver) and
# vcomp140.dll (OpenMP; `tona.exe` installs the Visual C++ Redistributable from Microsoft when it is missing). A DLL that may
# ship goes into scripts/release_imports.py (RELEASE_DLLS) and into WINDOWS_RUNTIME_FILES below: the one hook.
#
# Not reproducible bit for bit by this repository's rebuild (docs/maintain/release.md): the Visual Studio of the runner
# image is not pinned here, so the attestation of the CI build is the proof for these assets, as for macOS.
set -euo pipefail
export LC_ALL=C TZ=UTC

die() { printf 'release-build-windows: %s\n' "$*" >&2; exit 1; }

# The hook for runtime files: "ASSET_NAME|SOURCE_FILE" per entry; each ships as bin/<name> next to the programs. Empty:
# nothing from NVIDIA or Microsoft ships (docs/maintain/release.md, "Windows runtime files").
WINDOWS_RUNTIME_FILES=()

case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) ;; *) die "this script builds on Windows, in Git Bash" ;; esac
repo=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 1 ] || die "usage: release-build-windows.sh OUTDIR [--variant both|cpu|cuda] [--version X.Y.Z] [--seq N] [--expires-days D] [--changelog-file FILE] [--work DIR] [--cuda-archs LIST]"
out=$1
shift
variant=both version="" seq=1 expires_days=180 changelog_file="" work="" cuda_archs="80;86;89;120"
while [ $# -gt 0 ]; do
    case $1 in
    --variant) variant=${2:?}; shift 2 ;;
    --version) version=${2:?}; shift 2 ;;
    --seq) seq=${2:?}; shift 2 ;;
    --expires-days) expires_days=${2:?}; shift 2 ;;
    --changelog-file) changelog_file=${2:?}; shift 2 ;;
    --work) work=${2:?}; shift 2 ;;
    --cuda-archs) cuda_archs=${2:?}; shift 2 ;;
    *) die "unknown option $1" ;;
    esac
done
case $variant in
both | cpu | cuda) ;;
*) die "unknown --variant '$variant' (use both, cpu, or cuda)" ;;
esac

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

# Git Bash has a `link` (coreutils) that would hide the linker of Visual Studio: the folder of cl first
command -v cl >/dev/null && PATH="$(dirname "$(command -v cl)"):$PATH"
for tool in cl dumpbin cmake ninja python3 sha256sum tar cygpath; do
    command -v "$tool" >/dev/null || die "$tool is required but not on PATH (Visual Studio x64 environment)"
done
[ -n "${OPENSSL_ROOT_DIR:-}" ] || die "OPENSSL_ROOT_DIR is not set (OpenSSL 3 with static libraries)"
if [ "$variant" = both ] || [ "$variant" = cuda ]; then
    [ -n "${CUDA_PATH:-}" ] || die "CUDA_PATH is not set (required for the cuda variant)"
    command -v nvcc >/dev/null || [ -x "$CUDA_PATH/bin/nvcc.exe" ] || die "nvcc is required for the cuda variant"
fi

mkdir -p "$out"
out=$(cd "$out" && pwd)
[ -z "$(ls -A "$out")" ] || die "$out is not empty"
work=${work:-$out.work}
[ ! -e "$work" ] || die "$work exists; remove it or pass another --work"
mkdir -p "$work"
work=$(cd "$work" && pwd)
src=$work/src
mkdir -p "$src"
if [ "${TONA_KEEP_WORK:-0}" != 1 ]; then trap 'chmod -R u+w "$work/gomodcache" 2>/dev/null || true; rm -rf "$work"' EXIT; fi

echo "== Source: git archive $commit"
git archive --format=tar HEAD | tar -x -C "$src"

# Build tona-app.exe and tona-agent.exe once; both Windows variants ship the same static Go PIE binaries.
app_bin=$work/tona-app.exe
agent_bin=$work/tona-agent.exe
echo "== tona-app.exe and tona-agent.exe (Go static PIE, CGO_ENABLED=0)"
CGO_ENABLED=0 GOCACHE="$(cygpath -m "$work/gocache")" GOMODCACHE="$(cygpath -m "$work/gomodcache")" \
    "$src/scripts/go.sh" -C "$(cygpath -m "$src/app")" build -modcacherw -trimpath -buildvcs=false -buildmode=pie -ldflags="-s -w" \
    -o "$(cygpath -m "$app_bin")" ./cmd/tona-app
CGO_ENABLED=0 GOCACHE="$(cygpath -m "$work/gocache")" GOMODCACHE="$(cygpath -m "$work/gomodcache")" \
    "$src/scripts/go.sh" -C "$(cygpath -m "$src/app")" build -modcacherw -trimpath -buildvcs=false -buildmode=pie -ldflags="-s -w" \
    -o "$(cygpath -m "$agent_bin")" ./cmd/tona-agent

jobs=${TONA_JOBS:-$(nproc)}
ossl=$(cygpath -m "$OPENSSL_ROOT_DIR")  # static libraries from scripts/ci-openssl-windows.sh
declare -a specs=()

add_file() { # PLATFORM SOURCE ASSET PATH MODE
    install -m "$5" "$2" "$out/$3"
    specs+=("--file" "$3:$4:$5:$1")
}

write_licenses() { # PLATFORM OUTFILE
    local p=$1 dst=$2
    {
        printf '==== LICENSE (Tona) ====\n\n'
        cat "$src/LICENSE"
        for f in \
            "$src"/engine/third_party/LICENSE-* \
            "$src"/app/web/fonts/OFL-*.txt \
            "$src/release/licenses/go-app-LICENSES.txt" \
            "$src/release/licenses/pdfium-LICENSES.txt" \
            "$src/release/licenses/transcribe-LICENSE.txt"; do
            printf '\n==== %s ====\n\n' "${f#"$src"/}"
            cat "$f"
        done
        printf '\n==== OpenSSL 3 (statically linked into tona.exe): release/licenses/openssl-LICENSE.txt ====\n\n'
        cat "$src/release/licenses/openssl-LICENSE.txt"
        if [ "$p" = windows-x86_64-cuda ]; then
            printf '\n==== NVIDIA CUDA runtime ====\n\n'
            printf '%s\n' "Copyright (c) NVIDIA Corporation." \
                "tona-server.exe links the CUDA runtime statically (cudart_static.lib), which Attachment A of the NVIDIA CUDA" \
                "Toolkit EULA lists as distributable: https://docs.nvidia.com/cuda/eula/index.html. The NVIDIA display driver" \
                "supplies nvcuda.dll."
        fi
        printf '\n==== Microsoft Visual C++ runtime ====\n\n'
        printf '%s\n' "The C runtime is linked statically. OpenMP (vcomp140.dll) comes from the Microsoft Visual C++ Redistributable," \
            "which tona.exe installs from Microsoft's download when it is missing; it is not part of Tona."
    } >"$dst"
}

build_variant() { # PLATFORM BUILD_DIR EXTRA_CMAKE...
    local p=$1 bdir=$2
    shift 2
    echo "== Engine ($p, static runtimes, -j$jobs)"
    # TONA_RELEASE: no absolute paths in the programs, deterministic PE and PDB, static C runtime (engine/CMakeLists.txt)
    # and static CUDA runtime for the CUDA build (engine/backends/cuda/CMakeLists.txt). OpenSSL from static /MT libraries.
    cmake -S "$(cygpath -m "$src/engine")" -B "$(cygpath -m "$bdir")" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DTONA_RELEASE=ON -DTONA_MODEL=NUL -DTONA_LLAMACPP_BUILD=NUL \
        "-DOPENSSL_ROOT_DIR=$ossl" "-DOPENSSL_INCLUDE_DIR=$ossl/include" "-DOPENSSL_SSL_LIBRARY=$ossl/lib/libssl.lib" \
        "-DOPENSSL_CRYPTO_LIBRARY=$ossl/lib/libcrypto.lib" -DOPENSSL_USE_STATIC_LIBS=TRUE -DOPENSSL_MSVC_STATIC_RT=TRUE \
        "-DCMAKE_EXE_LINKER_FLAGS=ws2_32.lib crypt32.lib advapi32.lib user32.lib" "$@" >/dev/null
    cmake --build "$(cygpath -m "$bdir")" -j"$jobs" --target tona-server tona

    echo "== Assets ($p) into $out"
    add_file "$p" "$bdir/tona-server.exe" "$p-tona-server.exe" bin/tona-server.exe 0755
    add_file "$p" "$bdir/tona.exe" "$p-tona.exe" bin/tona.exe 0755
    add_file "$p" "$app_bin" "$p-tona-app.exe" bin/tona-app.exe 0755
    add_file "$p" "$agent_bin" "$p-tona-agent.exe" bin/tona-agent.exe 0755
    for entry in ${WINDOWS_RUNTIME_FILES[@]+"${WINDOWS_RUNTIME_FILES[@]}"}; do
        local name=${entry%%|*}
        add_file "$p" "${entry#*|}" "$p-$name" "bin/$name" 0644
    done

    # A program may import Windows system DLLs, nvcuda.dll and vcomp140.dll only (scripts/release_imports.py): anything else
    # is a file that is not shipped, and the program would not start on a clean Windows
    for f in tona-server.exe tona.exe tona-app.exe tona-agent.exe; do
        MSYS_NO_PATHCONV=1 dumpbin /dependents "$(cygpath -w "$out/$p-$f")" | python3 -I "$repo/scripts/release_imports.py" "$f" ||
            die "$p/$f imports a file the release does not ship"
    done

    local own=$p-tona-LICENSES.txt
    write_licenses "$p" "$out/$own"
    chmod 0644 "$out/$own"
    specs+=("--file" "$own:bin/tona-LICENSES.txt:0644:$p")
}

if [ "$variant" = both ] || [ "$variant" = cpu ]; then
    build_variant windows-x86_64 "$work/engine-cpu" -DTONA_BACKEND_CUDA=OFF
fi
if [ "$variant" = both ] || [ "$variant" = cuda ]; then
    build_variant windows-x86_64-cuda "$work/engine-cuda" -DTONA_BACKEND_CUDA=ON "-DTONA_CUDA_ARCHS=$cuda_archs" \
        "-DCMAKE_CUDA_COMPILER=$(cygpath -m "$CUDA_PATH")/bin/nvcc.exe"
fi

echo "== Manifest part and SHA256SUMS"
# The ROCm lock hash is a header field of every manifest; the Windows build has no ROCm but reads the same file
lock_sha=$(sha256sum "$src/toolchain/rocm-10.1.lock" | cut -d' ' -f1)
python3 -I "$repo/scripts/release_manifest.py" create --dir "$out" --output "$out/manifest.json" \
    --version "$version" --seq "$seq" --expires-days "$expires_days" --source-date-epoch "$SOURCE_DATE_EPOCH" \
    --commit "$commit" --lock-sha256 "$lock_sha" --changelog "$notes" "${specs[@]}"
# computed before the file exists, so that it does not list itself (as release-merge.sh does)
sums=$(cd "$out" && find . -maxdepth 1 -type f ! -name manifest.json | sed 's|^\./||' | sort | xargs sha256sum)
printf '%s\n' "$sums" >"$out/SHA256SUMS"
echo "done: $(find "$out" -maxdepth 1 -type f | wc -l | tr -d ' ') files, version $version, commit $commit"
