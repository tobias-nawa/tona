#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Fetch and verify the pinned NVIDIA CUDA 13.5.0 redistributable archives for linux-x86_64 into DEST.
# Mirrors scripts/ci-windows-toolchain.ps1 -Cuda (same redistrib_13.5.0.json pins, SHA-256 checked; NVIDIA CUDA Toolkit
# EULA applies, docs/contribute/licenses.md).
#
#   scripts/ci-linux-cuda-toolchain.sh DEST [DOWNLOAD_DIR]
set -euo pipefail
export LC_ALL=C

die() { printf 'ci-linux-cuda-toolchain: %s\n' "$*" >&2; exit 1; }

[ $# -ge 1 ] || die "usage: ci-linux-cuda-toolchain.sh DEST [DOWNLOAD_DIR]"
root=$1
dl=${2:-$root.dl}
redist=https://developer.download.nvidia.com/compute/cuda/redist

# redistrib_13.5.0.json of NVIDIA, linux-x86_64 entries
parts=(
    "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.5.37-archive.tar.xz|ac41262734f3c62cd75a502081cfae093b03b846d7f9274d8b1eb41f83209b96"
    "libnvvm/linux-x86_64/libnvvm-linux-x86_64-13.5.37-archive.tar.xz|8dd4866e387f0ce2259e8dcc91bebdbb59f84c6d4505b3bba46ae91b9a11dd16"
    "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-13.5.37-archive.tar.xz|26ca1b8963ce1b73e0e77113c711730545cacaaee7233c0526477d96d4c621fe"
    "cccl/linux-x86_64/cccl-linux-x86_64-13.3.5.0.6-archive.tar.xz|5139f641e72df6b0c64ee9e68cabaeafa9a5e36a4b1f7d370a1dc0dac62dd72f"
    "cuda_crt/linux-x86_64/cuda_crt-linux-x86_64-13.5.37-archive.tar.xz|0df5c0ca27392152f370751c82b27ff1ab67661e4810cfc7248e2e03479c9ae0"
    "cuda_profiler_api/linux-x86_64/cuda_profiler_api-linux-x86_64-13.5.25-archive.tar.xz|63dbdc39ef4fc892f94b8f10c65de41fed0fa4a7f5585e418eccdf68674e1976"
)

mkdir -p "$root" "$dl"
for entry in "${parts[@]}"; do
    rel=${entry%%|*}
    want=${entry#*|}
    arc=$dl/$(basename "$rel")
    curl -fsSL --retry 3 -o "$arc" "$redist/$rel"
    got=$(sha256sum "$arc" | cut -d' ' -f1)
    [ "$got" = "$want" ] || die "sha256 mismatch for $rel: got $got, want $want"
    tar -xJf "$arc" --strip-components=1 -C "$root"
done
# The redist archives put libraries in lib/, while nvcc.profile links from lib64/ (a link to the target directory in
# the full toolkit). Without it, CMake's CUDA compiler check fails: "cannot find -lcudadevrt".
[ -e "$root/lib64" ] || ln -s lib "$root/lib64"

if [ -n "${GITHUB_ENV:-}" ]; then
    printf 'CUDA_PATH=%s\nCUDAToolkit_ROOT=%s\n' "$root" "$root" >>"$GITHUB_ENV"
fi
if [ -n "${GITHUB_PATH:-}" ]; then
    printf '%s/bin\n' "$root" >>"$GITHUB_PATH"
fi
"$root/bin/nvcc" --version
