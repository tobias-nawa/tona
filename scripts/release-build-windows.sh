#!/usr/bin/env bash
# Build the Windows release assets from a clean copy of HEAD (git archive) and write them flat into OUTDIR with a
# manifest part (manifest.json) for windows-x86_64 (CPU backend), windows-x86_64-cuda (CUDA fatbinary), or both.
# Run in Git Bash on Windows with the MSVC x64 developer environment, cmake, ninja, python3, OpenSSL 3
# (OPENSSL_ROOT_DIR), and for the CUDA package the CUDA 13.5+ toolkit (CUDA_PATH).
#
#   scripts/release-build-windows.sh OUTDIR [--variant both|cpu|cuda] [--version X.Y.Z] [--seq N]
#                                    [--expires-days D] [--changelog-file FILE] [--work DIR]
#
# What each platform ships (flat asset names, docs/use/windows.md):
#   windows-x86_64:      tona-server.exe, tona.exe, OpenSSL 3 DLLs (if dynamic), tona-LICENSES.txt
#   windows-x86_64-cuda: same plus cudart64_13.dll and cublasLt64_13.dll (CUDA Toolkit EULA, Attachment A)
set -euo pipefail
export LC_ALL=C TZ=UTC

die() { printf 'release-build-windows: %s\n' "$*" >&2; exit 1; }

case "$(uname -s)" in
MINGW* | MSYS* | CYGWIN*) ;;
*) die "this script builds on Windows (Git Bash)" ;;
esac
repo=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 1 ] || die "usage: release-build-windows.sh OUTDIR [--variant both|cpu|cuda] [--version X.Y.Z] [--seq N] [--expires-days D] [--changelog-file FILE] [--work DIR]"
out=$1
shift
variant=both version="" seq=1 expires_days=180 changelog_file="" work=""
while [ $# -gt 0 ]; do
    case $1 in
    --variant) variant=${2:?}; shift 2 ;;
    --version) version=${2:?}; shift 2 ;;
    --seq) seq=${2:?}; shift 2 ;;
    --expires-days) expires_days=${2:?}; shift 2 ;;
    --changelog-file) changelog_file=${2:?}; shift 2 ;;
    --work) work=${2:?}; shift 2 ;;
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
python_bin=$(command -v python3 || command -v python || true)
[ -n "$python_bin" ] || die "python3 (or python) is required"
if [ -n "$changelog_file" ]; then
    notes=$("$python_bin" -I "$repo/scripts/release_notes.py" "$version" --file "$changelog_file") || exit 1
else
    notes=$(git show HEAD:CHANGELOG.md | "$python_bin" -I "$repo/scripts/release_notes.py" "$version" --file -) || exit 1
fi
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct HEAD)
export SOURCE_DATE_EPOCH

for tool in cmake ninja cl sha256sum; do
    command -v "$tool" >/dev/null || die "$tool is required (run from a Visual Studio x64 Developer prompt)"
done
[ -n "${OPENSSL_ROOT_DIR:-}" ] || die "OPENSSL_ROOT_DIR must point to OpenSSL 3"
if [ "$variant" = both ] || [ "$variant" = cuda ]; then
    [ -n "${CUDA_PATH:-}" ] || die "CUDA_PATH must point to the CUDA toolkit for the cuda variant"
    command -v nvcc >/dev/null || [ -x "$CUDA_PATH/bin/nvcc.exe" ] || die "nvcc not found under CUDA_PATH"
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
if [ "${TONA_KEEP_WORK:-0}" != 1 ]; then trap 'rm -rf "$work"' EXIT; fi

echo "== Source: git archive $commit"
git archive --format=tar HEAD | tar -x -C "$src"

jobs=${TONA_JOBS:-${NUMBER_OF_PROCESSORS:-4}}
declare -a specs=()

add_file() { # PLATFORM SOURCE ASSET PATH MODE
    cp -f "$2" "$out/$3"
    chmod "$5" "$out/$3"
    specs+=("--file" "$3:$4:$5:$1")
}

write_licenses() { # PLATFORM OUTFILE
    {
        printf '==== LICENSE (Tona) ====\n\n'
        cat "$src/LICENSE"
        for f in "$src"/engine/third_party/LICENSE-*; do
            printf '\n==== %s ====\n\n' "${f#"$src"/}"
            cat "$f"
        done
        printf '\n==== OpenSSL 3: licenses/openssl-LICENSE.txt ====\n\n'
        cat "$src/licenses/openssl-LICENSE.txt"
    } >"$2"
}

find_dll() { # DIR NAME
    for sub in bin bin/x64 .; do
        if [ -f "$1/$sub/$2" ]; then
            printf '%s\n' "$1/$sub/$2"
            return 0
        fi
    done
    return 1
}

build_variant() { # PLATFORM BUILD_DIR EXTRA_CMAKE...
    local p=$1 bdir=$2
    shift 2
    echo "== Engine ($p, -j$jobs)"
    cmake -S "$src/engine" -B "$bdir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DTONA_RELEASE=ON \
        -DTONA_MODEL=NUL -DTONA_LLAMACPP_BUILD=NUL "-DOPENSSL_ROOT_DIR=$OPENSSL_ROOT_DIR" "$@" >/dev/null
    cmake --build "$bdir" -j"$jobs" --target tona-server tona

    add_file "$p" "$bdir/tona-server.exe" "$p-tona-server.exe" bin/tona-server.exe 0755
    add_file "$p" "$bdir/tona.exe" "$p-tona.exe" bin/tona.exe 0755

    for dll in libssl-3-x64.dll libcrypto-3-x64.dll; do
        if dll_path=$(find_dll "$OPENSSL_ROOT_DIR" "$dll"); then
            add_file "$p" "$dll_path" "$p-$dll" "bin/$dll" 0644
        fi
    done

    if [ "$p" = windows-x86_64-cuda ]; then
        for dll in cudart64_13.dll cublasLt64_13.dll; do
            dll_path=$(find_dll "$CUDA_PATH" "$dll") || die "$dll missing under CUDA_PATH ($CUDA_PATH)"
            add_file "$p" "$dll_path" "$p-$dll" "bin/$dll" 0644
        done
    fi

    local lic=$p-tona-LICENSES.txt
    write_licenses "$p" "$out/$lic"
    chmod 0644 "$out/$lic"
    specs+=("--file" "$lic:bin/tona-LICENSES.txt:0644:$p")
}

if [ "$variant" = both ] || [ "$variant" = cpu ]; then
    build_variant windows-x86_64 "$work/engine-cpu" -DTONA_BACKEND_CUDA=OFF
fi
if [ "$variant" = both ] || [ "$variant" = cuda ]; then
    build_variant windows-x86_64-cuda "$work/engine-cuda" -DTONA_BACKEND_CUDA=ON \
        "-DCMAKE_CUDA_COMPILER=$CUDA_PATH/bin/nvcc.exe"
fi

echo "== Manifest part and SHA256SUMS"
lock_sha=$(sha256sum "$src/toolchain/rocm-10.1.lock" | cut -d' ' -f1)
"$python_bin" -I "$repo/scripts/release_manifest.py" create --dir "$out" --output "$out/manifest.json" \
    --version "$version" --seq "$seq" --expires-days "$expires_days" --source-date-epoch "$SOURCE_DATE_EPOCH" \
    --commit "$commit" --lock-sha256 "$lock_sha" --changelog "$notes" "${specs[@]}"
sums=$(cd "$out" && find . -maxdepth 1 -type f ! -name manifest.json | sed 's|^\./||' | sort | xargs sha256sum)
printf '%s\n' "$sums" >"$out/SHA256SUMS"
echo "done: $(find "$out" -maxdepth 1 -type f | wc -l | tr -d ' ') files, version $version, commit $commit"
