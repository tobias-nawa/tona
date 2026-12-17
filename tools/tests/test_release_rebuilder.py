# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The independent rebuilder: release-verify-build.sh --record writes a signed record, release-sign.sh
--rebuild-record accepts it in place of the local proof (check_rebuild_record in release-common.sh)."""

import hashlib
import subprocess
from pathlib import Path

import pytest
import test_release_proof
from conftest import ROOT
from test_release_proof import SUMS, TAG, run

proof_env = test_release_proof.proof_env

# -V is valid when the signature file names the public key file; -S writes such a signature for the key "rb1"
FAKE_MINISIGN = """#!/bin/sh
mode="" pub="" sig="" msg=""
while [ $# -gt 0 ]; do
    case $1 in
    -V) mode=V ;;
    -S) mode=S ;;
    -p) pub=$2; shift ;;
    -x) sig=$2; shift ;;
    -m) msg=$2; shift ;;
    -s | -t) shift ;;
    esac
    shift
done
if [ "$mode" = S ]; then echo "signed by rb1.pub" >"${sig:-$msg.minisig}"; exit 0; fi
[ "$mode" = V ] || exit 0
[ "$(cat "$sig")" = "signed by $(basename "$pub")" ]
"""
COMMIT = "a" * 40


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


DRAFT_SUMS = (
    f"{digest(b'boot')}  linux-x86_64-tona\n"
    f"{digest(b'app')}  linux-x86_64-hip-tona-app\n"
    f"{digest(b'win')}  windows-x86_64-tona.exe\n"
)


@pytest.fixture
def keys(tmp_path: Path) -> dict:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "minisign").write_text(FAKE_MINISIGN)
    (bindir / "minisign").chmod(0o755)
    keydir = tmp_path / "rebuilders"
    keydir.mkdir()
    (keydir / "rb1.pub").write_text("untrusted comment: rebuilder\nRWQ...\n")
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(DRAFT_SUMS)
    return {"bin": bindir, "keydir": keydir, "sums": sums, "tmp": tmp_path}


def write_record(path: Path, lines: str, tag: str = TAG, commit: str = COMMIT, signer: str = "rb1.pub") -> Path:
    path.write_text(f"tona-rebuild 1\ntag={tag}\ncommit={commit}\n{lines}")
    Path(f"{path}.minisig").write_text(f"signed by {signer}\n")
    return path


def check(k: dict, record: Path) -> subprocess.CompletedProcess:
    script = 'source "$1/scripts/release-common.sh"; check_rebuild_record "$2" "$3" "$4" "$5" "$6"'
    args = [str(ROOT), str(record), str(k["sums"]), TAG, COMMIT, str(k["keydir"])]
    env = {"PATH": f"{k['bin']}:/usr/bin:/bin"}
    return subprocess.run(["bash", "-c", script, "check", *args], env=env, capture_output=True, text=True, check=False)


def test_record_matching_the_draft_is_accepted(keys) -> None:
    lines = "".join(DRAFT_SUMS.splitlines(keepends=True)[:2])
    r = check(keys, write_record(keys["tmp"] / "rec", lines))
    assert r.returncode == 0, r.stderr
    assert "ok: rebuilt by rb1 (2 assets)" in r.stdout


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"signer": "other.pub"}, "no key in"),
        ({"commit": "b" * 40}, "is not for"),
        ({"tag": "v9.9.9"}, "is not for"),
        ({"lines": f"{digest(b'boot')}  linux-x86_64-tona\n{digest(b'evil')}  linux-x86_64-hip-tona-app\n"}, "differs"),
        ({"lines": f"{digest(b'boot')}  linux-x86_64-tona\n"}, "not in the rebuild record: linux-x86_64-hip-tona-app"),
        ({"lines": "nonsense\n"}, "malformed line"),
    ],
)
def test_record_is_refused(keys, change: dict, message: str) -> None:
    args = {"lines": "".join(DRAFT_SUMS.splitlines(keepends=True)[:2]), **change}
    r = check(keys, write_record(keys["tmp"] / "rec", **args))
    assert r.returncode != 0
    assert message in r.stderr


def test_record_without_signature_file_is_refused(keys) -> None:
    rec = write_record(keys["tmp"] / "rec", DRAFT_SUMS)
    Path(f"{rec}.minisig").unlink()
    r = check(keys, rec)
    assert r.returncode != 0
    assert "not found" in r.stderr


# Stands in for podman: finds the host directory mounted at /work and writes what FAKE_BUILD_MODE asks for
FAKE_PODMAN = """#!/bin/sh
if [ "$1" = unshare ]; then shift; exec "$@"; fi
echo run >>"${FAKE_PODMAN_LOG:-/dev/null}"
for arg in "$@"; do case $arg in *:/work) build=${arg%:/work} ;; esac; done
mkdir -p "$build/local"
case $FAKE_BUILD_MODE in
ok) cp "$FAKE_LOCAL_SUMS" "$build/local/SHA256SUMS" ;;
symlink) ln -s "$FAKE_SECRET" "$build/local/SHA256SUMS" ;;
dirlink) rm -rf "$build/local"; mkdir -p "$build/elsewhere"; cp "$FAKE_SECRET" "$build/elsewhere/SHA256SUMS";
    ln -s "$build/elsewhere" "$build/local" ;;
malformed) cp "$FAKE_SECRET" "$build/local/SHA256SUMS" ;;
fifo) mkfifo "$build/local/SHA256SUMS" ;;
fail) exit 1 ;;
esac
"""


def record_run(p: dict, mode: str, *extra: str) -> tuple[subprocess.CompletedProcess, Path]:
    bindir = Path(p["env"]["PATH"].split(":")[0])
    (bindir / "minisign").write_text(FAKE_MINISIGN)
    (bindir / "podman").write_text(FAKE_PODMAN)
    (bindir / "podman").chmod(0o755)
    key = p["tmp"] / "rb1.key"
    key.write_text("untrusted comment: minisign secret key\nRWRTY0Iy-SECRET\n")
    rec = p["tmp"] / "out.rebuild"
    env = {**p["env"], "FAKE_BUILD_MODE": mode, "FAKE_SECRET": str(key)}
    # The trusted checkout's script, the tag's checkout as --src: as release-rebuilder.sh runs it
    script = str(ROOT / "scripts/release-verify-build.sh")
    cmd = ["bash", script, TAG, "--src", str(p["repo"]), "--work", str(p["tmp"] / "w"), "--record", str(rec)]
    cmd += ["--record-key", str(key), *extra]
    return subprocess.run(cmd, env=env, cwd=p["tmp"], capture_output=True, text=True, check=False, timeout=60), rec


def test_verify_build_record_mode_writes_the_rebuilt_sums(proof_env) -> None:
    r, rec = record_run(proof_env, "ok")
    assert r.returncode == 0, r.stderr
    assert rec.read_text() == f"tona-rebuild 1\ntag={TAG}\ncommit={proof_env['commit']}\n{SUMS}"
    assert Path(f"{rec}.minisig").is_file()
    assert not proof_env["proofs"].exists() or not any(proof_env["proofs"].iterdir())


@pytest.mark.parametrize("mode", ["symlink", "dirlink", "malformed", "fifo"])
def test_verify_build_record_mode_never_copies_a_host_file(proof_env, mode: str) -> None:
    r, rec = record_run(proof_env, mode)
    assert r.returncode != 0
    assert "do not trust this build" in r.stderr
    assert not rec.exists()
    assert "SECRET" not in r.stdout + r.stderr


@pytest.mark.parametrize("extra", [["--host"], []])
def test_verify_build_record_options_are_checked(proof_env, extra: list) -> None:
    script = str(ROOT / "scripts/release-verify-build.sh")
    cmd = ["bash", script, TAG, "--src", str(proof_env["repo"]), "--record", str(proof_env["tmp"] / "rec"), *extra]
    r = run(cmd, proof_env["env"], cwd=proof_env["tmp"])
    assert r.returncode != 0
    assert "--record needs --record-key and the container" in r.stderr


def sign_with_record(p: dict, signer: str) -> subprocess.CompletedProcess:
    bindir = Path(p["env"]["PATH"].split(":")[0])
    (bindir / "minisign").write_text(FAKE_MINISIGN)
    (p["repo"] / "release/rebuilders").mkdir()
    (p["repo"] / "release/rebuilders/rb1.pub").write_text("untrusted comment: rebuilder\nRWQ...\n")
    rec = write_record(p["tmp"] / "rec", SUMS, commit=p["commit"], signer=signer)
    dl = p["tmp"] / "dl"
    dl.mkdir()
    script = str(p["repo"] / "scripts/release-sign.sh")
    cmd = ["bash", script, TAG, "--seq", "1", "--dir", str(dl), "--rebuild-record", str(rec)]
    return run([*cmd, "--pubkey", str(p["repo"] / "release/main.pub")], p["env"], cwd=p["repo"])


def test_sign_accepts_a_rebuild_record_in_place_of_the_proof(proof_env) -> None:
    r = sign_with_record(proof_env, "rb1.pub")
    assert "ok: rebuilt by rb1 (1 assets)" in r.stdout, r.stdout + r.stderr
    assert "FAKE-GH-REACHED-ATTESTATION" in r.stderr


def test_sign_refuses_a_record_of_an_unknown_rebuilder(proof_env) -> None:
    r = sign_with_record(proof_env, "other.pub")
    assert r.returncode != 0
    assert "no key in" in r.stderr
    assert "FAKE-GH-REACHED-ATTESTATION" not in r.stderr


def rebuilder(p: dict, mode: str, *extra: str) -> subprocess.CompletedProcess:
    """release-rebuilder.sh of this checkout against a clone of the fixture repository (tag v0.0.1)."""
    bindir = Path(p["env"]["PATH"].split(":")[0])
    (bindir / "minisign").write_text(FAKE_MINISIGN)
    (bindir / "podman").write_text(FAKE_PODMAN)
    (bindir / "podman").chmod(0o755)
    clone = p["tmp"] / "clone"
    if not clone.exists():
        test_release_proof.git(p["tmp"], "clone", "-q", str(p["repo"]), str(clone))
    key = p["tmp"] / "rb1.key"
    key.write_text("secret")
    env = {**p["env"], "FAKE_BUILD_MODE": mode, "FAKE_PODMAN_LOG": str(p["tmp"] / "podman.log")}
    script = str(ROOT / "scripts/release-rebuilder.sh")
    cmd = ["bash", script, "--clone", str(clone), "--out", str(p["tmp"] / "out"), "--key", str(key)]
    cmd += ["--work", str(p["tmp"] / "w"), *extra]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, timeout=60)


def builds(p: dict) -> int:
    log = p["tmp"] / "podman.log"
    return len(log.read_text().splitlines()) if log.exists() else 0


def test_rebuilder_publishes_a_record(proof_env) -> None:
    r = rebuilder(proof_env, "ok")
    assert r.returncode == 0, r.stderr
    out = proof_env["tmp"] / "out"
    assert (out / f"{TAG}.rebuild").read_text().startswith(f"tona-rebuild 1\ntag={TAG}\n")
    assert (out / f"{TAG}.rebuild.minisig").is_file()
    assert rebuilder(proof_env, "ok").returncode == 0
    assert builds(proof_env) == 1


def test_rebuilder_retries_a_failed_tag_only_after_a_day(proof_env) -> None:
    r = rebuilder(proof_env, "fail")
    assert r.returncode == 0
    assert "tried again in a day" in r.stderr
    marker = proof_env["tmp"] / "out/.partial" / f"{TAG}.failed"
    assert marker.is_file()
    assert "skipped" in rebuilder(proof_env, "fail").stdout
    assert builds(proof_env) == 1
    marker.write_text("0\n")
    assert rebuilder(proof_env, "ok").returncode == 0
    assert builds(proof_env) == 2
    assert not marker.exists()


def test_rebuilder_ignores_tags_before_since(proof_env) -> None:
    r = rebuilder(proof_env, "ok", "--since", "v9.9.9")
    assert r.returncode == 0, r.stderr
    assert builds(proof_env) == 0
