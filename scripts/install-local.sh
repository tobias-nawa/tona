#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Build Tona from the local checkout and install unsigned developer binaries into the release directory layout
# (~/.local/share/tona/versions/dev + current + ~/.local/bin). Intended for developers only.
#
#   scripts/install-local.sh [--yes] [--no-build] [--dry-run] [--help]
#
# Environment overrides (useful for tests):
#   TONA_INSTALL_DIR  install root (default: ${XDG_DATA_HOME:-$HOME/.local/share}/tona)
#   TONA_BIN_DIR      symlink directory on PATH (default: $HOME/.local/bin)
#   TONA_WORK_DIR     checkout work directory holding build outputs (default: <repo>/work)
set -euo pipefail

die() { printf 'install-local: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: scripts/install-local.sh [--yes] [--no-build] [--dry-run] [--help]

Build unsigned developer binaries from this checkout and install them into the
local Tona release layout (~/.local/share/tona/versions/dev, current, ~/.local/bin).

Options:
  -y, --yes       Skip the confirmation prompt
      --no-build  Skip running `just build/app/parse/agent`; install existing work/build outputs
      --dry-run   Print planned install paths without modifying any files
  -h, --help      Show this help
EOF
}

yes=0
no_build=0
dry_run=0
while [ $# -gt 0 ]; do
    case $1 in
    -y | --yes) yes=1; shift ;;
    --no-build) no_build=1; shift ;;
    --dry-run) dry_run=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
    esac
done

[ "$(id -u)" -ne 0 ] || die "refusing to install as root"

repo=$(cd "$(dirname "$0")/.." && pwd)
default_install_dir="${XDG_DATA_HOME:-$HOME/.local/share}/tona"
default_bin_dir="$HOME/.local/bin"
install_dir="${TONA_INSTALL_DIR:-$default_install_dir}"
bin_dir="${TONA_BIN_DIR:-$default_bin_dir}"
work_dir="${TONA_WORK_DIR:-$repo/work}"

printf '%s\n' \
    "Warning: local source installation (unverified developer build)." \
    "This installs unsigned binaries built from your local checkout into ~/.local/share/tona and ~/.local/bin." \
    "It is not a verified release build and is intended for developers only." >&2
if [ "$install_dir" != "$default_install_dir" ] || [ "$bin_dir" != "$default_bin_dir" ]; then
    printf 'Target paths: install_dir=%s bin_dir=%s\n' "$install_dir" "$bin_dir" >&2
fi

if [ "$yes" -ne 1 ]; then
    printf 'Agree? [Y/n] ' >&2
    if ! IFS= read -r answer; then
        die "aborted (no input; pass --yes for non-interactive runs)"
    fi
    answer=${answer#"${answer%%[![:space:]]*}"}
    answer=${answer%"${answer##*[![:space:]]}"}
    case "$answer" in
    "" | y | Y | yes | YES | Yes) ;;
    *) die "aborted" ;;
    esac
fi

os=$(uname -s)

if [ "$dry_run" -eq 1 ]; then
    printf 'dry-run: repo=%s\n' "$repo"
    printf 'dry-run: install_dir=%s (mode 0700)\n' "$install_dir"
    printf 'dry-run: version_dir=%s/versions/dev\n' "$install_dir"
    printf 'dry-run: current=%s/current -> versions/dev\n' "$install_dir"
    printf 'dry-run: bin_dir=%s (symlinks: tona, tona-app, tona-agent)\n' "$bin_dir"
    if [ "$no_build" -eq 0 ]; then
        if [ "$os" = Linux ]; then
            printf 'dry-run: would run just build, just app, just agent, just parse\n'
        else
            printf 'dry-run: would run just build, just app, just agent\n'
        fi
    fi
    exit 0
fi

if [ "$no_build" -eq 0 ]; then
    command -v just >/dev/null 2>&1 || die "just is required to build from source (pass --no-build to install existing outputs)"
    (
        cd "$repo"
        echo "== Building engine (just build)"
        just build
        echo "== Building tona-app (just app)"
        just app
        echo "== Building tona-agent (just agent)"
        just agent
        if [ "$os" = Linux ]; then
            echo "== Building tona-parse (just parse)"
            just parse
        fi
    )
fi

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

atomic_symlink() {
    local target=$1 link_path=$2 tmp="${2}.tmp.$$"
    rm -f "$tmp"
    ln -s "$target" "$tmp"
    if command -v python3 >/dev/null 2>&1; then
        python3 -I -c 'import os, sys; os.replace(sys.argv[1], sys.argv[2])' "$tmp" "$link_path"
    else
        mv -Tf "$tmp" "$link_path"
    fi
}

write_tona_licenses() {
    local dst=$1
    {
        printf '==== LICENSE (Tona) ====\n\n'
        cat "$repo/LICENSE"
        for f in \
            "$repo"/engine/third_party/LICENSE-* \
            "$repo"/app/web/fonts/OFL-*.txt \
            "$repo/release/licenses/go-app-LICENSES.txt" \
            "$repo/release/licenses/pdfium-LICENSES.txt" \
            "$repo/release/licenses/transcribe-LICENSE.txt"; do
            [ -f "$f" ] || continue
            printf '\n==== %s ====\n\n' "${f#"$repo"/}"
            cat "$f"
        done
        if [ "$os" = Darwin ]; then
            for f in "$repo/release/licenses/llvm-LICENSE.TXT" "$repo/release/licenses/openssl-LICENSE.txt"; do
                [ -f "$f" ] || continue
                printf '\n==== %s ====\n\n' "${f#"$repo"/}"
                cat "$f"
            done
        fi
    } >"$dst"
    chmod 0644 "$dst"
}

engine_build="$work_dir/build/engine"
app_build="$work_dir/build/app"
parse_build="$work_dir/build/parse"

[ -f "$engine_build/tona" ] || die "missing $engine_build/tona (run without --no-build or run \`just build\` first)"
[ -f "$engine_build/tona-server" ] || die "missing $engine_build/tona-server (run without --no-build or run \`just build\` first)"

mkdir -p "$install_dir"
chmod 0700 "$install_dir"
mkdir -p "$install_dir/versions"

stage="$install_dir/versions/.dev.tmp.$$"
rm -rf "$stage"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/bin"

install -m 0755 "$engine_build/tona" "$stage/bin/tona"
install -m 0755 "$engine_build/tona-server" "$stage/bin/tona-server"

for opt_bin in \
    "$app_build/tona-app:tona-app" \
    "$app_build/tona-agent:tona-agent" \
    "$parse_build/tona-parse:tona-parse"; do
    src_bin=${opt_bin%%:*}
    bin_name=${opt_bin#*:}
    if [ -f "$src_bin" ]; then
        install -m 0755 "$src_bin" "$stage/bin/$bin_name"
    fi
done

for opt_lib in \
    "$parse_build/libpdfium.so" \
    "$parse_build/libpdfium.dylib" \
    "$engine_build/tona.metallib"; do
    if [ -f "$opt_lib" ]; then
        install -m 0644 "$opt_lib" "$stage/bin/$(basename "$opt_lib")"
    fi
done

if [ -d "$work_dir/transcribe" ]; then
    transcribe_lib_name="libtranscribe.so"
    transcribe_ext="so"
    if [ "$os" = Darwin ]; then
        transcribe_lib_name="libtranscribe.dylib"
        transcribe_ext="dylib"
    fi
    transcribe_lib=$(find "$work_dir/transcribe" -maxdepth 4 -type f -name "$transcribe_lib_name" 2>/dev/null | sort | tail -n 1 || true)
    if [ -n "$transcribe_lib" ]; then
        install -m 0644 "$transcribe_lib" "$stage/bin/$transcribe_lib_name"
        transcribe_dir=$(dirname "$transcribe_lib")
        for ggml_lib in "$transcribe_dir"/libggml*."$transcribe_ext"; do
            [ -f "$ggml_lib" ] || continue
            install -m 0644 "$ggml_lib" "$stage/bin/$(basename "$ggml_lib")"
        done
    fi
fi

# Wire ROCm runtime symlink when the local ROCm toolchain is installed.
hipconfig="$work_dir/rocm-10.1/bin/hipconfig"
if [ -x "$hipconfig" ] && [ -f "$repo/toolchain/rocm-10.1.lock" ]; then
    rocm_path=$("$hipconfig" --rocmpath 2>/dev/null || true)
    if [ -n "$rocm_path" ] && [ -d "$rocm_path/lib" ]; then
        lock12=$(sha256_file "$repo/toolchain/rocm-10.1.lock" | cut -c1-12)
        mkdir -p "$install_dir/runtime"
        rt_link="$install_dir/runtime/rocm-$lock12"
        if [ ! -e "$rt_link" ] || [ -L "$rt_link" ]; then
            atomic_symlink "$rocm_path/lib" "$rt_link"
        fi
        ln -s "../../runtime/rocm-$lock12" "$stage/lib"
    fi
fi

write_tona_licenses "$stage/tona-LICENSES.txt"
install -m 0644 "$stage/tona-LICENSES.txt" "$stage/bin/tona-LICENSES.txt"

target_version="$install_dir/versions/dev"
rm -rf "$target_version"
mv "$stage" "$target_version"
atomic_symlink "versions/dev" "$install_dir/current"

mkdir -p "$bin_dir"
atomic_symlink "$install_dir/current/bin/tona" "$bin_dir/tona"
if [ -f "$target_version/bin/tona-app" ]; then
    atomic_symlink "$install_dir/current/bin/tona-app" "$bin_dir/tona-app"
fi
if [ -f "$target_version/bin/tona-agent" ]; then
    atomic_symlink "$install_dir/current/bin/tona-agent" "$bin_dir/tona-agent"
fi

echo ""
echo "Installed local developer build:"
echo "  root:    $install_dir (mode 0700)"
echo "  version: $target_version"
echo "  current: $install_dir/current -> versions/dev"
echo "  links:   $bin_dir"
case ":${PATH:-}:" in
*":$bin_dir:"*) ;;
*) echo "Note: $bin_dir is not on your PATH. Add it to run tona commands directly." ;;
esac
echo ""
echo "Next steps:"
echo "  tona            open the control center"
echo "  tona setup      configure models and services"
echo "  tona doctor     verify your installation and GPU"
echo "  tona uninstall  remove this installation"
