#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Builds OpenSSL 4 from the pinned release tarball and installs it under PREFIX (CI job engine-openssl4; also runs
# on a developer machine: nothing outside PREFIX and WORKDIR is touched). Tona uses only the EVP, PEM, BIO and X509
# interfaces; the job checks that the updater and its tests still build and pass against the 4.x series.
# usage: scripts/ci-openssl4.sh PREFIX WORKDIR
# The checksum is the one the OpenSSL project publishes next to the tarball (openssl-4.1.0.tar.gz.sha256, equal to the
# value computed from the download on 2026-11-30). A new version is a new pair of lines here and a new row in
# docs/contribute/licenses.md.
set -euo pipefail

version=4.1.0
sha256=50c17baf54cb008f6ce42d50deb4b28050a1aad711636cabd4b241c7e90cc2fd
url="https://github.com/openssl/openssl/releases/download/openssl-${version}/openssl-${version}.tar.gz"

[[ $# -eq 2 ]] || { echo "usage: $0 PREFIX WORKDIR" >&2; exit 2; }
prefix=$1
work=$2
mkdir -p "$prefix" "$work"
# OpenSSL's Configure is Perl; the modules ship in separate packages on Fedora (perl-core has them all)
perl -MFindBin -MIPC::Cmd -MFile::Compare -MFile::Copy -MTime::Piece -e1 ||
    { echo "Perl modules for OpenSSL's Configure are missing: install perl-core (Fedora) or perl-modules (Debian)" >&2; exit 1; }
tarball="$work/openssl-${version}.tar.gz"

curl -fsSL --retry 3 --connect-timeout 30 --max-time 600 -o "$tarball" "$url"
echo "${sha256}  ${tarball}" | sha256sum -c -
tar -C "$work" -xzf "$tarball"
cd "$work/openssl-${version}"
# no-docs: the manual pages need pod tools that the container does not have; libdir=lib: one library directory
./Configure --prefix="$prefix" --libdir=lib no-docs no-tests
make -j"$(nproc)"
make install_sw
LD_LIBRARY_PATH="$prefix/lib" "$prefix/bin/openssl" version
