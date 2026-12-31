#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Builds OpenSSL 3 from the pinned release tarball as hardened static libraries (libssl.a, libcrypto.a) and installs
# them under PREFIX: the OpenSSL of the Linux release builds (scripts/release-build.sh,
# scripts/release-build-linux-cuda.sh, scripts/release-verify-build.sh, and jobs build-linux-hip / build-linux-cuda of
# .github/workflows/release.yml).
# no-asm: compiles every object through the C compiler with full hardening flags (-fPIC, -fcf-protection=full,
# -fstack-protector-strong, -D_FORTIFY_SOURCE=3) so tools/check_hardening.py sees full CET IBT/SHSTK marks on tona;
# signature check and HTTPS startup latency do not depend on OpenSSL assembly.
# Reproducibility: builds with a fixed canonical --prefix (/opt/tona-openssl) via DESTDIR and requires
# SOURCE_DATE_EPOCH (from the caller or HEAD commit timestamp) so crypto/buildinf.h DATE, MODULESDIR, ENGINESDIR,
# and CFLAGS are byte-identical across CI and scripts/release-verify-build.sh.
#
# usage: scripts/ci-openssl-linux.sh PREFIX WORKDIR
# The checksum matches scripts/ci-openssl-windows.sh (openssl-3.5.10.tar.gz.sha256, 3.5 LTS series). A new version is
# a new pair of lines here, in scripts/ci-openssl-windows.sh, and in docs/contribute/licenses.md.
set -euo pipefail
export LC_ALL=C TZ=UTC

version=3.5.10
sha256=809c73022dfbda5dc7c6c6908cb838d59cbbace61c02f4e6b5cbf0b3c456ca03
url="https://github.com/openssl/openssl/releases/download/openssl-${version}/openssl-${version}.tar.gz"
canonical_prefix=/opt/tona-openssl

[[ $# -eq 2 ]] || { echo "usage: $0 PREFIX WORKDIR" >&2; exit 2; }
prefix=$1
work=$2
mkdir -p "$prefix" "$work"
prefix=$(cd "$prefix" && pwd)
work=$(cd "$work" && pwd)

if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
    repo_root=$(cd "$(dirname "$0")/.." && pwd)
    SOURCE_DATE_EPOCH=$(git -C "$repo_root" log -1 --format=%ct HEAD 2>/dev/null) || {
        echo "SOURCE_DATE_EPOCH must be set (or run inside a git checkout)" >&2
        exit 1
    }
fi
[[ $SOURCE_DATE_EPOCH =~ ^[0-9]+$ ]] || {
    echo "SOURCE_DATE_EPOCH must be a Unix timestamp, got '$SOURCE_DATE_EPOCH'" >&2
    exit 1
}
export SOURCE_DATE_EPOCH

perl -MFindBin -MIPC::Cmd -MFile::Compare -MFile::Copy -MTime::Piece -e1 ||
    { echo "Perl modules for OpenSSL's Configure are missing: install perl-core (Fedora) or perl (Debian/Ubuntu)" >&2; exit 1; }

tarball="$work/openssl-${version}.tar.gz"
curl -fsSL --retry 3 --connect-timeout 30 --max-time 600 -o "$tarball" "$url"
echo "${sha256}  ${tarball}" | sha256sum -c -
rm -rf "${work:?}/openssl-${version}" "${work:?}/destdir"
tar -C "$work" -xzf "$tarball"
cd "$work/openssl-${version}"

arch_flags=()
case "$(uname -m)" in
x86_64) arch_flags=(-march=x86-64-v3 -mtune=generic -fcf-protection=full) ;;
aarch64 | arm64) arch_flags=(-mbranch-protection=standard) ;;
esac

export ZERO_AR_DATE=1
./Configure no-asm no-shared no-tests no-docs \
    "--prefix=$canonical_prefix" --libdir=lib --openssldir=/etc/ssl \
    -fPIC -O2 -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3 \
    -fstack-protector-strong -fstack-clash-protection \
    "-ffile-prefix-map=$work=/openssl" -Wdate-time \
    "${arch_flags[@]}"
make -j"${TONA_JOBS:-$(nproc)}"
make DESTDIR="$work/destdir" install_sw
rm -rf "${prefix:?}/bin" "${prefix:?}/include" "${prefix:?}/lib"
cp -a "$work/destdir$canonical_prefix/." "$prefix/"
ls "$prefix/lib"
