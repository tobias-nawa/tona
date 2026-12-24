#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Which areas a change touches, as `name=true|false` lines (appended to $GITHUB_OUTPUT when set).
# usage: scripts/ci-changes.sh EVENT BASE HEAD
# The jobs of tests.yml, fuzz.yml and check.yml read these lines (the `changes` job of each workflow; the table of
# area to job is at the top of tests.yml). Anything but a pull request, and a pull request that changes CI itself,
# turns every area on.
#
#   shared     code every build reads (core, models, gguf, server, cpu, apps, testing, third_party, the build files,
#              toolchain, data, release, scripts) and every path of a C++ area that no other rule names: all jobs run
#   hip        engine/backends/hip/   (host tests and tools compile in every engine build; device code needs ROCm, no job has it)
#   cuda       engine/backends/cuda/  (built with nvcc by engine-windows-cuda only; its host plan test builds everywhere)
#   metal      engine/backends/metal/ (built by engine-macos only)
#   installer  installer/ and engine/update/ (both go into the `tona` program of every engine build)
#   parsers    engine/update/         (the signature and manifest parsers that fuzz.sh reads; the other fuzz inputs live in
#              shared modules, so `shared` already starts the fuzz job)
#   cpp        any of the C++ areas above (kept for readers of the old output)
#   py          anything that is not documentation and not a backend: a Python test or a gate can read it
#   ci          engine CI workflows (tests.yml, fuzz.yml, release.yml), CodeQL config, and CI helper scripts: all jobs run
#   app         app/, data/contracts/, and the Go/PDFium toolchains (ui-app)
#   mobile      mobile/ (owned by mobile.yml; no engine build reads it)
#   windows     a source or build file the Windows jobs compile differently: a name with win32, windows, msvc or .ps1,
#               the CMake files outside the backends (an MSVC build breaks on a CMake change more often than on code),
#               and the host tests of the hip and cuda backends with the headers those tests include
#   macos       the same for engine-macos: a name with macos, darwin or apple, Objective-C++ (.mm), the CMake files, the
#               host tests of the hip and cuda backends and their headers
#   win_release Windows release packaging, bundling scripts, release/ and toolchain/ files (release-build-windows)
# A path that matches no rule sets `shared`: a new directory never skips a job by accident. On a pull request `shared`
# starts the Linux jobs only; the platform jobs (Windows, macOS) and the deep ones (sanitizers, hardening) run there for
# their own areas and after the merge, when a push to main turns every area on (#263).
set -euo pipefail

[[ $# -eq 3 ]] || { echo "usage: $0 EVENT BASE HEAD" >&2; exit 2; }
event=$1
base=$2
head=$3

areas=(shared hip cuda metal installer parsers py ci app mobile windows macos win_release)
declare -A on
for a in "${areas[@]}"; do on[$a]=false; done

# platform PATH: sets windows and macos for a file of engine/ or installer/ (or a CMake file) that one platform
# compiles on its own; backends and documentation have their own areas or none
platform() {
    local f=$1 lower=${1,,}
    case "$f" in
        engine/backends/hip/* | engine/backends/cuda/* | engine/backends/metal/*) return ;;
        engine/* | installer/* | CMakeLists.txt | CMakePresets.json) ;;
        *) return ;;
    esac
    case "$lower" in *.md) return ;; esac
    case "$lower" in
        *win32* | *windows* | *msvc* | *_win.* | *_win_* | *.ps1 | *.manifest | engine/apps/tona_bench.cpp)
            on[windows]=true ;;
    esac
    case "$lower" in
        *macos* | *darwin* | *apple* | *_mac.* | *.mm | engine/base/io/uring_pread.cpp | engine/apps/tona_bench.cpp | engine/apps/tona_width_nll.cpp | engine/cpu/experts/experts_unsupported.cpp | engine/cpu/ops/gemm_neon.cpp)
            on[macos]=true ;;
    esac
    case "$f" in CMakeLists.txt | */CMakeLists.txt | *.cmake | CMakePresets.json) on[windows]=true on[macos]=true ;; esac
}

# host_built PATH: a file of the hip or cuda backend that every engine build compiles on every platform: a host test, the
# registration of the hip tests, and a header such as platform/*.h that one of those tests includes (#1424: a test
# that includes a header with GCC builtins broke the MSVC build, and no Windows job ran for the change)
host_built() {
    case "$1" in
        engine/backends/hip/unit_tests.cmake | engine/backends/hip/tests/*.cpp | engine/backends/cuda/tests/*.cpp)
            return 0 ;;
        engine/backends/hip/*.h | engine/backends/cuda/*.h)
            git grep -qF "\"${1#engine/}\"" -- 'engine/backends/hip/tests/*.cpp' 'engine/backends/cuda/tests/*.cpp' ;;
        *) return 1 ;;
    esac
}

# classify PATH: sets the areas of one changed file
classify() {
    local f=$1
    case "$f" in
        .github/workflows/tests.yml | .github/workflows/fuzz.yml | .github/workflows/release.yml | .github/codeql/* | engine/cmake/hardening.cmake | scripts/ci-changes.sh | scripts/github-setup.sh | scripts/ci-windows-toolchain.ps1 | scripts/pr-base.sh | scripts/ci-openssl4.sh | tools/check_hardening.py)
            on[ci]=true ;;
    esac
    case "$f" in
        scripts/release-*.sh | scripts/release_*.py | scripts/ci-openssl-windows.sh | scripts/ci-libomp-windows.sh | scripts/ci-windows-toolchain.ps1 | release/* | toolchain/* | .github/workflows/release.yml | .github/workflows/tests.yml)
            on[win_release]=true ;;
    esac
    case "$f" in
        app/* | data/contracts/* | toolchain/go.toml | toolchain/pdfium.toml | scripts/go.sh | scripts/pdfium.sh | scripts/test-backup-containers.sh | tools/fullstack_e2e.py)
            on[app]=true ;;
    esac
    case "$f" in
        scripts/release-build-windows.sh | scripts/install.ps1 | scripts/ci-openssl-windows.sh | scripts/ci-libomp-windows.sh)
            on[windows]=true ;;
    esac
    case "$f" in
        tools/gen_app_icons.py)
            on[macos]=true ;;
    esac
    platform "$f"
    if host_built "$f"; then on[windows]=true on[macos]=true; fi
    # Backends first: their CMake files and markdown belong to the backend, not to the build or to the documentation
    case "$f" in
        engine/backends/hip/*) on[hip]=true; return ;;
        engine/backends/cuda/*) on[cuda]=true; return ;;
        engine/backends/metal/*) on[metal]=true; return ;;
        engine/update/*) on[installer]=true on[parsers]=true on[py]=true; return ;;
        installer/*) on[installer]=true on[py]=true; return ;;
    esac
    # Engine-invoked gates in tests.yml: run the fast Linux tier without Windows, CUDA, Metal, or Playwright
    case "$f" in
        tools/gates/tidy.py | tools/gates/coverage_gate.py | tools/gates/coverage-floor.json | tools/gates/openmp.py)
            on[shared]=true on[py]=true; return ;;
    esac
    # Build-time C++ code generators for tona_offer and tona_install_core (embedded into both engine and installer)
    case "$f" in
        tools/gen_installer_data.py | tools/gen_offer_data.py | tools/gen_app_icons.py)
            on[installer]=true on[shared]=true on[py]=true; return ;;
    esac
    # Not C++ and read by nothing the engine jobs build. Mobile companion apps run their own workflow (mobile.yml).
    # Other non-doc paths can still be read by a Python test or gate.
    case "$f" in
        mobile/*) on[mobile]=true; return ;;
        engine/*/tests/*) on[shared]=true on[py]=true; return ;;
        docs/* | research/* | communication/* | *.md | LICENSE | release/licenses/*) return ;;
        tools/* | bench/* | app/* | data/contracts/* | .github/* | .agents/* | .claude/* | .pre-commit-config.yaml | .gitattributes | .gitignore | .aider.conf.yml | .clangd | pyproject.toml | ruff.toml)
            on[py]=true; return ;;
        scripts/*.sh) ;;
        scripts/*) on[py]=true; return ;;
    esac
    # Everything else is C++-relevant or unknown: engine/ (every other module), toolchain/, release/, data/, build files,
    # scripts/*.sh, and any path no rule above names
    on[shared]=true on[py]=true
}

if [[ "$event" != pull_request ]]; then
    for a in "${areas[@]}"; do on[$a]=true; done
else
    # Three dots: the changes of the head since the merge base, not what the base gained meanwhile
    mapfile -d '' -t files < <(git diff -z --no-renames --name-only "$base...$head")
    wait $!
    for f in "${files[@]}"; do classify "$f"; done
fi

cpp=false
for a in shared hip cuda metal installer parsers; do [[ ${on[$a]} == true ]] && cpp=true; done
printf 'cpp=%s\n' "$cpp" | tee -a "${GITHUB_OUTPUT:-/dev/null}"
for a in "${areas[@]}"; do printf '%s=%s\n' "$a" "${on[$a]}"; done | tee -a "${GITHUB_OUTPUT:-/dev/null}"
