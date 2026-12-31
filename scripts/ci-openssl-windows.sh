#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Builds OpenSSL 3 from the pinned release tarball as static libraries for the static C runtime (/MT) and installs it
# under PREFIX: the OpenSSL of the Windows release (scripts/release-build-windows.sh, jobs build-windows-cuda of release.yml and
# release-build-windows of tests.yml). Runs in Git Bash from a Visual Studio x64 environment (nmake, cl on PATH) with the
# native Windows Perl of the runner image (Strawberry Perl; the Perl of Git Bash cannot configure a VC target).
# no-asm: no NASM needed; the speed of the signature check and of HTTPS does not matter for Tona.
#
# usage: scripts/ci-openssl-windows.sh PREFIX WORKDIR
# The checksum is the one the OpenSSL project publishes next to the tarball (openssl-3.5.10.tar.gz.sha256, equal to the
# value computed from the download on 2026-12-01). 3.5 is an LTS series. A new version is a new pair of lines here and a
# new row in docs/contribute/licenses.md.
set -euo pipefail

version=3.5.10
sha256=809c73022dfbda5dc7c6c6908cb838d59cbbace61c02f4e6b5cbf0b3c456ca03
url="https://github.com/openssl/openssl/releases/download/openssl-${version}/openssl-${version}.tar.gz"

[[ $# -eq 2 ]] || { echo "usage: $0 PREFIX WORKDIR" >&2; exit 2; }
prefix=$1
work=$2
mkdir -p "$prefix" "$work"
prefix=$(cd "$prefix" && pwd)
work=$(cd "$work" && pwd)
perl_exe=${TONA_WINDOWS_PERL:-/c/Strawberry/perl/bin/perl.exe}
[[ -x $perl_exe ]] || { echo "native Windows Perl not found at $perl_exe (set TONA_WINDOWS_PERL)" >&2; exit 1; }
# Git Bash has a `link` (coreutils) that nmake would find before the linker of Visual Studio: the folder of cl first
PATH="$(dirname "$(command -v cl)"):$PATH"
command -v nmake >/dev/null || { echo "nmake is not on PATH: run in a Visual Studio x64 environment" >&2; exit 1; }

tarball="$work/openssl-${version}.tar.gz"
curl -fsSL --retry 3 --connect-timeout 30 --max-time 600 -o "$tarball" "$url"
echo "${sha256}  ${tarball}" | sha256sum -c -
tar -C "$work" -xzf "$tarball"
cd "$work/openssl-${version}"
# no-shared: static libraries (libssl.lib, libcrypto.lib); CFLAGS=-MT after the default /MD: the last one wins
"$perl_exe" Configure VC-WIN64A no-asm no-shared no-tests no-docs "--prefix=$(cygpath -m "$prefix")" \
    "--openssldir=$(cygpath -m "$prefix")/ssl" CFLAGS=-MT
nmake
nmake install_sw
ls "$prefix/lib"
