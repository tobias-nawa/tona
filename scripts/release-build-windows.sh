#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Build the Windows release assets from a clean copy of HEAD (git archive) and write them flat into OUTDIR with a
# manifest part (manifest.json) for windows-x86_64 (CPU backend), windows-x86_64-cuda (CUDA fatbinary),
# windows-x86_64-hip (AMD HIP fatbinary), or both CPU and CUDA. The Linux builds (release-build.sh,
# release-build-linux-cuda.sh) and the macOS build (release-build-macos.sh) write their own parts;
# scripts/release-merge.sh joins them into the manifest that gets signed (docs/maintain/release.md). Runs in Git Bash,
# as the other scripts do on Windows (docs/use/windows.md), in CI (.github/workflows/release.yml) and on a Windows PC.
#
#   scripts/release-build-windows.sh OUTDIR [--variant both|cpu|cuda|hip] [--version X.Y.Z] [--seq N]
#                                    [--expires-days D] [--changelog-file FILE] [--work DIR]
#                                    [--cuda-archs "80;86;89;120"] [--hip-archs "gfx1101;gfx1200;gfx1201"]
#
# Options as in release-build.sh. Needs, on PATH, from a Visual Studio x64 environment (vcvars64): cl, dumpbin, cmake, ninja;
# nvcc of the CUDA Toolkit (CUDA_PATH) for the cuda/both variants; ROCm core SDK (ROCM_PATH) and upstream LLVM OpenMP
# (LIBOMP_ROOT_DIR, built by scripts/ci-libomp-windows.sh) for the hip variant; OpenSSL 3 as static /MT libraries
# (OPENSSL_ROOT_DIR; scripts/ci-openssl-windows.sh builds them from the pinned tarball); python3, git.
#
# What each platform ships (flat asset names, docs/maintain/release.md):
#   <platform>-tona-server.exe   the server (CPU for windows-x86_64, CUDA for windows-x86_64-cuda, HIP for windows-x86_64-hip)
#   <platform>-tona.exe          setup, control center, commands, agents and updater in one program
#   <platform>-tona-app.exe      local browser chat and notes app (Go static PIE)
#   <platform>-tona-agent.exe    always-on schedule and notification daemon (Go static PIE)
#   <platform>-tona-parse.exe    sandboxed document parser (Go PIE with cgo and pinned PDFium)
#   <platform>-pdfium.dll        pinned native PDFium library placed next to tona-parse.exe
#   <platform>-transcribe.dll    pinned speech-to-text runtime and CPU ggml*.dll placed next to tona-server.exe
#   <platform>-libomp.dll        (windows-x86_64-hip only) upstream LLVM OpenMP runtime built with static /MT CRT
#   <platform>-tona-LICENSES.txt Tona, vendored code, PDFium, transcribe.cpp, OpenSSL, and backend runtime notes
# All variants ship pinned pdfium.dll next to tona-parse.exe and pinned transcribe.dll + CPU ggml*.dll next to
# tona-server.exe (ggml-vulkan.dll is omitted: audio runs on CPU by default), and windows-x86_64-hip also ships
# upstream LLVM libomp.dll. The C runtime (/MT), the CUDA runtime (cudart_static) and OpenSSL are linked into Tona's
# executables. What the programs still import is checked with dumpbin and scripts/release_imports.py: Windows system
# DLLs, RELEASE_DLLS, nvcuda.dll (NVIDIA driver), amdhip64_7.dll (AMD Radeon display driver), vcomp140.dll (OpenMP for
# MSVC builds; `tona.exe` installs VC++ Redist when missing, which also provides the CRT DLLs imported by prebuilt
# transcribe.dll/ggml*.dll), and libomp.dll for windows-x86_64-hip (shipped next to the programs and
# Authenticode-signed). A DLL that may ship for all variants goes into scripts/release_imports.py (RELEASE_DLLS) and
# WINDOWS_RUNTIME_FILES below: the one hook.
#
# Not reproducible bit for bit by this repository's rebuild (docs/maintain/release.md): the Visual Studio of the runner
# image is not pinned here, so the attestation of the CI build is the proof for these assets, as for macOS.
set -euo pipefail
export LC_ALL=C TZ=UTC

die() { printf 'release-build-windows: %s\n' "$*" >&2; exit 1; }

# The hook for runtime files: "ASSET_NAME|SOURCE_FILE" per entry; each ships as bin/<name> next to the programs.
# Populated below with pinned pdfium.dll and transcribe.dll + CPU ggml*.dll; nothing from NVIDIA or Microsoft ships.
WINDOWS_RUNTIME_FILES=()

find_mingw_gcc() {
    local cand
    for cand in \
        "${CC:-}" \
        "$(command -v x86_64-w64-mingw32-gcc 2>/dev/null || true)" \
        "/c/msys64/mingw64/bin/gcc.exe" \
        "/c/msys64/ucrt64/bin/gcc.exe" \
        "/c/mingw64/bin/gcc.exe" \
        "/c/ProgramData/mingw64/mingw64/bin/gcc.exe" \
        "/c/Strawberry/c/bin/gcc.exe" \
        "$(command -v gcc 2>/dev/null || true)"; do
        [ -n "$cand" ] && [ -x "$cand" ] || continue
        if "$cand" -dumpmachine 2>/dev/null | grep -qi 'x86_64.*mingw'; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) ;; *) die "this script builds on Windows, in Git Bash" ;; esac
repo=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 1 ] || die "usage: release-build-windows.sh OUTDIR [--variant both|cpu|cuda|hip] [--version X.Y.Z] [--seq N] [--expires-days D] [--changelog-file FILE] [--work DIR] [--cuda-archs LIST] [--hip-archs LIST]"
out=$1
shift
variant=both version="" seq=1 expires_days=180 changelog_file="" work="" cuda_archs="80;86;89;120" hip_archs="gfx1101;gfx1200;gfx1201"
while [ $# -gt 0 ]; do
    case $1 in
    --variant) variant=${2:?}; shift 2 ;;
    --version) version=${2:?}; shift 2 ;;
    --seq) seq=${2:?}; shift 2 ;;
    --expires-days) expires_days=${2:?}; shift 2 ;;
    --changelog-file) changelog_file=${2:?}; shift 2 ;;
    --work) work=${2:?}; shift 2 ;;
    --cuda-archs) cuda_archs=${2:?}; shift 2 ;;
    --hip-archs) hip_archs=${2:?}; shift 2 ;;
    *) die "unknown option $1" ;;
    esac
done
case $variant in
both | cpu | cuda | hip) ;;
*) die "unknown --variant '$variant' (use both, cpu, cuda, or hip)" ;;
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
if [ "$variant" = hip ]; then
    [ -n "${ROCM_PATH:-}" ] || die "ROCM_PATH is not set (required for the hip variant)"
    [ -x "$ROCM_PATH/lib/llvm/bin/amdclang++.exe" ] || die "amdclang++.exe not found under ROCM_PATH ($ROCM_PATH)"
    [ -x "$ROCM_PATH/lib/llvm/bin/clang++.exe" ] || die "clang++.exe not found under ROCM_PATH ($ROCM_PATH)"
    [ -n "${LIBOMP_ROOT_DIR:-}" ] || die "LIBOMP_ROOT_DIR is not set (upstream LLVM libomp built by scripts/ci-libomp-windows.sh)"
    [ -f "$LIBOMP_ROOT_DIR/bin/libomp.dll" ] || die "libomp.dll not found under LIBOMP_ROOT_DIR ($LIBOMP_ROOT_DIR)"
    [ -f "$LIBOMP_ROOT_DIR/lib/libomp.lib" ] || die "libomp.lib not found under LIBOMP_ROOT_DIR ($LIBOMP_ROOT_DIR)"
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

# Build tona-app.exe and tona-agent.exe once; all Windows variants ship the same static Go PIE binaries.
app_bin=$work/tona-app.exe
agent_bin=$work/tona-agent.exe
echo "== tona-app.exe and tona-agent.exe (Go static PIE, CGO_ENABLED=0)"
CGO_ENABLED=0 GOCACHE="$(cygpath -m "$work/gocache")" GOMODCACHE="$(cygpath -m "$work/gomodcache")" \
    "$src/scripts/go.sh" -C "$(cygpath -m "$src/app")" build -modcacherw -trimpath -buildvcs=false -buildmode=pie -ldflags="-s -w" \
    -o "$(cygpath -m "$app_bin")" ./cmd/tona-app
CGO_ENABLED=0 GOCACHE="$(cygpath -m "$work/gocache")" GOMODCACHE="$(cygpath -m "$work/gomodcache")" \
    "$src/scripts/go.sh" -C "$(cygpath -m "$src/app")" build -modcacherw -trimpath -buildvcs=false -buildmode=pie -ldflags="-s -w" \
    -o "$(cygpath -m "$agent_bin")" ./cmd/tona-agent

parse_bin=$work/tona-parse.exe
pdfium_dir=$("$src/scripts/pdfium.sh")
WINDOWS_RUNTIME_FILES=("pdfium.dll|$pdfium_dir/bin/pdfium.dll")

echo "== Speech-to-text runtime (pinned transcribe.dll and CPU ggml*.dll)"
transcribe_lib=$(TONA_TRANSCRIBE_LANE=cpu-vulkan TONA_TRANSCRIBE_DIR="$work/transcribe" "$src/scripts/transcribe.sh")
transcribe_dir=$(dirname "$transcribe_lib")
TRANSCRIBE_DLLS=(transcribe.dll ggml.dll ggml-base.dll)
transcribe_cpu_dlls=()
for f in "$transcribe_dir"/ggml-cpu-*.dll; do
    [ -f "$f" ] || continue
    transcribe_cpu_dlls+=("$(basename "$f")")
done
[ "${#transcribe_cpu_dlls[@]}" -gt 0 ] || die "no ggml-cpu-*.dll backends found in $transcribe_dir"
TRANSCRIBE_DLLS+=("${transcribe_cpu_dlls[@]}")
for tdll in "${TRANSCRIBE_DLLS[@]}"; do
    [ -f "$transcribe_dir/$tdll" ] || die "missing $tdll in $transcribe_dir"
    WINDOWS_RUNTIME_FILES+=("$tdll|$transcribe_dir/$tdll")
done
mingw_gcc=$(find_mingw_gcc) || die "MinGW-w64 x86_64 gcc is required to build tona-parse.exe with cgo"
echo "== tona-parse.exe (Go PIE with cgo, MinGW $mingw_gcc, and pinned PDFium)"
(
    eval "$("$src/scripts/pdfium.sh" env)"
    mingw_dir=$(dirname "$mingw_gcc")
    cc_win=$(cygpath -m "$mingw_gcc")
    src_win=$(cygpath -m "$src")
    work_win=$(cygpath -m "$work")
    # Put MinGW ahead of MSVC/Git Bash so cgo invokes GNU ld/as instead of MSVC link.exe or coreutils link.
    export PATH="$mingw_dir:$PATH"
    export CC="$cc_win"
    export CGO_CFLAGS="$CGO_CFLAGS -ffile-prefix-map=$src_win=. -ffile-prefix-map=$work_win=build"
    GOCACHE="$(cygpath -m "$work/gocache")" GOMODCACHE="$(cygpath -m "$work/gomodcache")" \
        "$src/scripts/go.sh" -C "$(cygpath -m "$src/app/parse")" build -modcacherw -trimpath -buildvcs=false -buildmode=pie -ldflags="-s -w" \
        -o "$(cygpath -m "$parse_bin")" ./cmd/tona-parse
)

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
        if [ "$p" = windows-x86_64-hip ]; then
            printf '\n==== libomp.dll (LLVM OpenMP runtime): release/licenses/llvm-LICENSE.TXT ====\n\n'
            cat "$src/release/licenses/llvm-LICENSE.TXT"
            printf '\n==== AMD HIP runtime ====\n\n'
            printf '%s\n' "tona-server.exe imports amdhip64_7.dll from the standard AMD Radeon Windows display driver;" \
                "no AMD ROCm SDK files ship with Tona."
        fi
        printf '\n==== Microsoft Visual C++ runtime ====\n\n'
        printf '%s\n' "Tona executables link the C runtime statically. OpenMP (vcomp140.dll, used by CPU and CUDA builds)" \
            "and the C/C++ runtime DLLs imported by prebuilt transcribe.dll and ggml*.dll come from the Microsoft Visual" \
            "C++ Redistributable, which tona.exe installs from Microsoft's download when it is missing; it is not part of Tona."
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
        "-DOPENSSL_CRYPTO_LIBRARY=$ossl/lib/libcrypto.lib" "-DSSL_EAY=$ossl/lib/libssl.lib" \
        "-DLIB_EAY=$ossl/lib/libcrypto.lib" -DOPENSSL_USE_STATIC_LIBS=TRUE -DOPENSSL_MSVC_STATIC_RT=TRUE \
        "$@" >/dev/null
    cmake --build "$(cygpath -m "$bdir")" -j"$jobs" --target tona-server tona

    echo "== Assets ($p) into $out"
    add_file "$p" "$bdir/tona-server.exe" "$p-tona-server.exe" bin/tona-server.exe 0755
    add_file "$p" "$bdir/tona.exe" "$p-tona.exe" bin/tona.exe 0755
    add_file "$p" "$app_bin" "$p-tona-app.exe" bin/tona-app.exe 0755
    add_file "$p" "$agent_bin" "$p-tona-agent.exe" bin/tona-agent.exe 0755
    add_file "$p" "$parse_bin" "$p-tona-parse.exe" bin/tona-parse.exe 0755
    local -a extra_imports=()
    if [ "$p" = windows-x86_64-hip ]; then
        add_file "$p" "$LIBOMP_ROOT_DIR/bin/libomp.dll" "$p-libomp.dll" bin/libomp.dll 0644
        MSYS_NO_PATHCONV=1 dumpbin /dependents "$(cygpath -w "$out/$p-libomp.dll")" |
            python3 -I "$repo/scripts/release_imports.py" libomp.dll ||
            die "$p/libomp.dll imports a non-system DLL"
        extra_imports=(--allow-dll libomp.dll)
    fi
    for entry in ${WINDOWS_RUNTIME_FILES[@]+"${WINDOWS_RUNTIME_FILES[@]}"}; do
        local name=${entry%%|*}
        add_file "$p" "${entry#*|}" "$p-$name" "bin/$name" 0644
    done

    # Tona executables and pdfium.dll may import Windows system DLLs, RELEASE_DLLS, GPU display driver DLLs,
    # vcomp140.dll, and (for HIP) libomp.dll only; prebuilt transcribe.dll and ggml*.dll may also import the VC++
    # Redistributable CRT DLLs installed by tona.exe.
    for f in tona-server.exe tona.exe tona-app.exe tona-agent.exe tona-parse.exe pdfium.dll; do
        MSYS_NO_PATHCONV=1 dumpbin /dependents "$(cygpath -w "$out/$p-$f")" |
            python3 -I "$repo/scripts/release_imports.py" ${extra_imports[@]+"${extra_imports[@]}"} "$f" ||
            die "$p/$f imports a file the release does not ship"
    done
    for f in "${TRANSCRIBE_DLLS[@]}"; do
        MSYS_NO_PATHCONV=1 dumpbin /dependents "$(cygpath -w "$out/$p-$f")" | python3 -I "$repo/scripts/release_imports.py" --allow-vcredist-crt "$f" ||
            die "$p/$f imports a file the release does not ship"
    done

    local own=$p-tona-LICENSES.txt
    write_licenses "$p" "$out/$own"
    chmod 0644 "$out/$own"
    specs+=("--file" "$own:bin/tona-LICENSES.txt:0644:$p")
}

if [ "$variant" = both ] || [ "$variant" = cpu ]; then
    build_variant windows-x86_64 "$work/engine-cpu" -DTONA_BACKEND_CUDA=OFF -DTONA_BACKEND_HIP=OFF \
        "-DCMAKE_EXE_LINKER_FLAGS=ws2_32.lib crypt32.lib advapi32.lib user32.lib"
fi
if [ "$variant" = both ] || [ "$variant" = cuda ]; then
    build_variant windows-x86_64-cuda "$work/engine-cuda" -DTONA_BACKEND_CUDA=ON -DTONA_BACKEND_HIP=OFF \
        "-DCMAKE_EXE_LINKER_FLAGS=ws2_32.lib crypt32.lib advapi32.lib user32.lib" \
        "-DTONA_CUDA_ARCHS=$cuda_archs" "-DCMAKE_CUDA_COMPILER=$(cygpath -m "$CUDA_PATH")/bin/nvcc.exe"
fi
if [ "$variant" = hip ]; then
    rocm=$(cygpath -m "$ROCM_PATH")
    libomp=$(cygpath -m "$LIBOMP_ROOT_DIR")
    export ROCM_PATH="$rocm"
    export TONA_HIPCXX="$rocm/lib/llvm/bin/amdclang++.exe"
    build_variant windows-x86_64-hip "$work/engine-hip" -DTONA_BACKEND_CUDA=OFF -DTONA_BACKEND_HIP=ON \
        "-DCMAKE_EXE_LINKER_FLAGS=-lws2_32 -lcrypt32 -ladvapi32 -luser32" \
        "-DTONA_HIP_ARCHS=$hip_archs" \
        "-DCMAKE_CXX_COMPILER=$rocm/lib/llvm/bin/clang++.exe" \
        "-DCMAKE_HIP_COMPILER=$rocm/lib/llvm/bin/amdclang++.exe" \
        "-DCMAKE_HIP_FLAGS=--rocm-path=$rocm --rocm-device-lib-path=$rocm/lib/llvm/amdgcn/bitcode" \
        "-DCMAKE_CXX_FLAGS=-isystem $libomp/include" \
        "-DOpenMP_CXX_FLAGS=-fopenmp=libomp" \
        "-DOpenMP_CXX_LIB_NAMES=libomp" \
        "-DOpenMP_libomp_LIBRARY=$libomp/lib/libomp.lib"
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
