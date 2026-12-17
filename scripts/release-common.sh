# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# shellcheck shell=bash
# Shared by release-sign.sh and release-verify-build.sh (source it).

# The one place that names the GitHub repository for the release scripts; the workflow uses github.repository.
# TONA_RELEASE_REPO overrides it, e.g. for a fork.
TONA_RELEASE_REPO=${TONA_RELEASE_REPO:-tobias-nawa/tona}
# The signing workflow whose attestations are accepted
export TONA_RELEASE_WORKFLOW=$TONA_RELEASE_REPO/.github/workflows/release.yml

die() { printf '%s: %s\n' "$(basename "$0")" "$*" >&2; exit 1; }

need() {
    local tool
    for tool in "$@"; do command -v "$tool" >/dev/null || die "$tool is required but not installed"; done
}

# A tag the release workflow builds: vX.Y.Z or vX.Y.Z-rc.N
check_tag() {
    [[ $1 =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-rc\.[1-9][0-9]*)?$ ]] || die "tag must look like v1.2.3 or v1.2.3-rc.1, got '$1'"
}

# Proof that this machine rebuilt the tag and got the draft's hashes (written by release-verify-build.sh, required by
# release-sign.sh). Per user and outside /tmp; TONA_RELEASE_PROOF_DIR overrides it for tests.
proof_file() {
    printf '%s/%s.proof\n' "${TONA_RELEASE_PROOF_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/tona/release}" "$1"
}

# A signed record of an independent rebuilder (release-verify-build.sh --record) stands in for the local proof: a key in
# KEYDIR (release/rebuilders/*.pub) signed it, it names this tag and commit, every hash in it is in the draft's
# SHA256SUMS, and it covers every asset the Linux HIP rebuild produces.
check_rebuild_record() {
    local record=$1 sums=$2 tag=$3 commit=$4 keydir=$5 pub signer=""
    [ -f "$record" ] && [ -f "$record.minisig" ] || die "rebuild record $record or $record.minisig not found"
    for pub in "$keydir"/*.pub; do
        [ -f "$pub" ] || continue
        if minisign -V -q -p "$pub" -m "$record" -x "$record.minisig" >/dev/null 2>&1; then
            signer=$(basename "$pub" .pub)
            break
        fi
    done
    [ -n "$signer" ] || die "rebuild record $record: no key in $keydir signed it"
    [ "$(sed -n 1p "$record")" = "tona-rebuild 1" ] && [ "$(sed -n 2p "$record")" = "tag=$tag" ] &&
        [ "$(sed -n 3p "$record")" = "commit=$commit" ] || die "rebuild record is not for $tag at commit $commit"
    python3 -I - "$record" "$sums" <<'PY' || die "rebuild record by $signer does not match the draft: do not sign"
import re
import sys

def names(lines):
    out = set()
    for line in lines:
        digest, sep, name = line.partition("  ")
        if not sep or not re.fullmatch(r"[0-9a-f]{64}", digest) or not name:
            sys.exit(f"malformed line: {line!r}")
        out.add(name)
    return out

record = open(sys.argv[1], encoding="utf-8").read().splitlines()[3:]
draft = open(sys.argv[2], encoding="utf-8").read().splitlines()
rebuilt, listed = names(record), names(draft)
differ = sorted(set(record) - set(draft))
if differ:
    sys.exit("differs from the draft:\n" + "\n".join(differ))
rebuildable = re.compile(r"linux-x86_64-hip-.+|linux-x86_64-tona|rocm-.+|tona-server")
missing = sorted(n for n in listed if rebuildable.fullmatch(n) and n not in rebuilt)
if missing:
    sys.exit("not in the rebuild record: " + ", ".join(missing))
PY
    echo "ok: rebuilt by $signer ($(($(wc -l <"$record") - 3)) assets)"
}
