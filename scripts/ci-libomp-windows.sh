#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Builds upstream LLVM OpenMP (libomp.dll + libomp.lib + omp.h) from the pinned llvm-project source tarball with the
# static C runtime (/MT) and installs it under PREFIX: the OpenMP runtime for the Windows HIP release
# (scripts/release-build-windows.sh --variant hip, job build-windows-hip of release.yml). Why: MSVC's libomp140.x86_64.dll
# lives in debug_nonredist and is not shipped by vc_redist.x64.exe; building upstream libomp.dll with /MT produces a
# redistributable Apache-2.0-with-LLVM-exception DLL that depends only on KERNEL32.dll and PSAPI.DLL.
#
# usage: scripts/ci-libomp-windows.sh PREFIX WORKDIR
set -euo pipefail

version=22.1.8
sha256=922f1817a0df7b1489272d18134ee0087a8b068828f87ac63b9861b1a9965888
url="https://github.com/llvm/llvm-project/releases/download/llvmorg-${version}/llvm-project-${version}.src.tar.xz"

[[ $# -eq 2 ]] || { echo "usage: $0 PREFIX WORKDIR" >&2; exit 2; }
prefix=$1
work=$2
mkdir -p "$prefix" "$work"
prefix=$(cd "$prefix" && pwd)
work=$(cd "$work" && pwd)

# Git Bash has a `link` (coreutils) that would hide the Visual Studio linker: put the folder of cl first
command -v cl >/dev/null || { echo "cl is not on PATH: run in a Visual Studio x64 environment" >&2; exit 1; }
PATH="$(dirname "$(command -v cl)"):$PATH"
for tool in cmake ninja dumpbin curl sha256sum tar cygpath; do
    command -v "$tool" >/dev/null || { echo "$tool is not on PATH" >&2; exit 1; }
done

tarball="$work/llvm-project-${version}.src.tar.xz"
curl -fsSL --retry 3 --connect-timeout 30 --max-time 600 -o "$tarball" "$url"
echo "${sha256}  ${tarball}" | sha256sum -c -
src_dir="llvm-project-${version}.src"
tar -C "$work" -xf "$tarball" "${src_dir}/openmp" "${src_dir}/cmake"

jobs=${TONA_JOBS:-$(nproc)}
bdir="$work/build"
cmake -S "$(cygpath -m "$work/${src_dir}/openmp")" -B "$(cygpath -m "$bdir")" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_INSTALL_PREFIX=$(cygpath -m "$prefix")" \
    -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded \
    -DOPENMP_STANDALONE_BUILD=ON \
    -DLIBOMP_ENABLE_SHARED=ON \
    -DLIBOMP_OMPT_SUPPORT=OFF \
    -DLIBOMP_USE_HWLOC=OFF \
    -DLIBOMP_INSTALL_ALIASES=OFF \
    -DOPENMP_ENABLE_LIBOMPTARGET=OFF
cmake --build "$(cygpath -m "$bdir")" -j"$jobs"
cmake --install "$(cygpath -m "$bdir")"
ls -l "$prefix/bin/libomp.dll" "$prefix/lib/libomp.lib"
