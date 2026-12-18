# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The local rebuild proof: release-verify-build.sh writes it, release-sign.sh refuses to sign without it."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import ROOT

TAG = "v0.0.1"
SUMS = "{}  tona-server\n".format(hashlib.sha256(b"server\n").hexdigest())
# Stands in for gh: "release download" copies the draft, everything else (the attestation check) fails with a marker
FAKE_GH = """#!/bin/sh
if [ "$1 $2" = "release download" ]; then
    while [ $# -gt 0 ]; do [ "$1" = --dir ] && out=$2; shift; done
    cp "$FAKE_DRAFT"/* "$out"/
    exit 0
fi
echo "FAKE-GH-REACHED-ATTESTATION" >&2
exit 1
"""
# The container has neither diff nor minisign; the scripts only check that they exist (the tests never sign)
FAKE_MINISIGN = """#!/bin/sh
exit 0
"""
FAKE_DIFF = """#!/usr/bin/env python3
import sys

sys.exit(0 if open(sys.argv[-2], "rb").read() == open(sys.argv[-1], "rb").read() else 1)
"""
FAKE_BUILD = """#!/bin/sh
mkdir -p "$1"
cp "$FAKE_LOCAL_SUMS" "$1/SHA256SUMS"
"""


def run(cmd: list, env: dict, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, check=False)


def git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def proof_env(tmp_path: Path):
    """A throw-away checkout with the release scripts, a tag, a fake draft and a proof directory."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    for name in ("release-verify-build.sh", "release-sign.sh", "release-common.sh", "release_manifest.py"):
        shutil.copy(ROOT / "scripts" / name, repo / "scripts" / name)
    (repo / "scripts/release-build.sh").write_text(FAKE_BUILD)
    (repo / "scripts/release-build.sh").chmod(0o755)
    (repo / "release").mkdir()
    shutil.copy(ROOT / "release/main.pub", repo / "release/main.pub")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "x")
    git(repo, "tag", TAG)
    commit = git(repo, "rev-parse", "HEAD")

    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "tona-server").write_bytes(b"server\n")
    (draft / "SHA256SUMS").write_text(SUMS)
    (draft / "manifest.json").write_text(
        json.dumps({"version": "0.0.1", "commit": commit, "files": [{"asset": "tona-server"}]})
    )
    local_sums = tmp_path / "local-sums"
    local_sums.write_text(SUMS)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "gh").write_text(FAKE_GH)
    (bindir / "gh").chmod(0o755)
    for name, body in (("minisign", FAKE_MINISIGN), ("diff", FAKE_DIFF)):
        (bindir / name).write_text(body)
        (bindir / name).chmod(0o755)
    proofs = tmp_path / "state"
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "TONA_RELEASE_PROOF_DIR": str(proofs),
        "FAKE_DRAFT": str(draft),
        "FAKE_LOCAL_SUMS": str(local_sums),
    }
    return {
        "repo": repo,
        "draft": draft,
        "proofs": proofs,
        "env": env,
        "commit": commit,
        "local_sums": local_sums,
        "tmp": tmp_path,
    }


def verify(p: dict, ref: Path | None = None) -> subprocess.CompletedProcess:
    cmd = [
        "bash",
        str(p["repo"] / "scripts/release-verify-build.sh"),
        TAG,
        "--local",
        str(ref or p["draft"]),
        "--work",
        str(p["tmp"] / "work"),
    ]
    return run(cmd, p["env"], cwd=p["repo"])


def sign(p: dict) -> subprocess.CompletedProcess:
    cmd = [
        "bash",
        str(p["repo"] / "scripts/release-sign.sh"),
        TAG,
        "--seq",
        "1",
        "--dir",
        str(p["tmp"] / "dl"),
        "--pubkey",
        str(p["repo"] / "release/main.pub"),
    ]
    (p["tmp"] / "dl").mkdir(exist_ok=True)
    return run(cmd, p["env"], cwd=p["repo"])


def test_match_writes_proof(proof_env) -> None:
    r = verify(proof_env)
    assert r.returncode == 0, r.stderr
    lines = (proof_env["proofs"] / f"{TAG}.proof").read_text().splitlines()
    assert lines == [
        f"tag={TAG}",
        f"commit={proof_env['commit']}",
        "sha256sums=" + hashlib.sha256(SUMS.encode()).hexdigest(),
    ]


def test_mismatch_writes_nothing_and_removes_stale_proof(proof_env) -> None:
    assert verify(proof_env).returncode == 0
    proof_env["local_sums"].write_text("{}  tona-server\n".format("0" * 64))
    r = verify(proof_env)
    assert r.returncode != 0
    assert not (proof_env["proofs"] / f"{TAG}.proof").exists()


def test_sign_refuses_without_proof(proof_env) -> None:
    r = sign(proof_env)
    assert r.returncode != 0
    assert f"scripts/release-verify-build.sh {TAG}" in r.stderr
    assert "FAKE-GH-REACHED-ATTESTATION" not in r.stderr


def test_sign_refuses_proof_of_another_commit(proof_env) -> None:
    assert verify(proof_env).returncode == 0
    proof = proof_env["proofs"] / f"{TAG}.proof"
    proof.write_text(proof.read_text().replace(proof_env["commit"], "a" * 40))
    r = sign(proof_env)
    assert r.returncode != 0
    assert "another tag or commit" in r.stderr


def test_sign_refuses_changed_draft(proof_env) -> None:
    assert verify(proof_env).returncode == 0
    (proof_env["draft"] / "tona-server").write_bytes(b"other\n")
    (proof_env["draft"] / "SHA256SUMS").write_text("{}  tona-server\n".format(hashlib.sha256(b"other\n").hexdigest()))
    r = sign(proof_env)
    assert r.returncode != 0
    assert "draft changed" in r.stderr


def test_sign_accepts_matching_proof(proof_env) -> None:
    assert verify(proof_env).returncode == 0
    r = sign(proof_env)
    assert "ok: rebuilt locally" in r.stdout
    assert "FAKE-GH-REACHED-ATTESTATION" in r.stderr


def add_install_scripts(p: dict, sh_bytes: bytes | None, ps1_bytes: bytes | None) -> None:
    """Adds linux-x86_64-tona to the draft manifest and optionally writes install.sh and install.ps1."""
    for name in ("install.sh", "install.ps1"):
        (p["repo"] / "scripts" / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    linux_bytes = b"ubuntu-24.04-tona\n"
    (p["draft"] / "linux-x86_64-tona").write_bytes(linux_bytes)
    lines = [
        SUMS,
        f"{hashlib.sha256(linux_bytes).hexdigest()}  linux-x86_64-tona\n",
    ]
    for name, content in (("install.sh", sh_bytes), ("install.ps1", ps1_bytes)):
        if content is not None:
            (p["draft"] / name).write_bytes(content)
            lines.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
    (p["draft"] / "SHA256SUMS").write_text("".join(sorted(lines, key=lambda s: s.split()[1])))
    (p["draft"] / "manifest.json").write_text(
        json.dumps(
            {
                "version": "0.0.1",
                "commit": p["commit"],
                "files": [{"asset": "tona-server"}, {"asset": "linux-x86_64-tona"}],
            }
        )
    )


def test_sign_accepts_matching_install_scripts(proof_env) -> None:
    add_install_scripts(
        proof_env,
        (ROOT / "scripts/install.sh").read_bytes(),
        (ROOT / "scripts/install.ps1").read_bytes(),
    )
    assert verify(proof_env).returncode == 0
    r = sign(proof_env)
    assert "ok: rebuilt locally" in r.stdout
    assert "FAKE-GH-REACHED-ATTESTATION" in r.stderr


def test_sign_refuses_tampered_install_script(proof_env) -> None:
    add_install_scripts(proof_env, b"#!/bin/sh\necho tampered\n", (ROOT / "scripts/install.ps1").read_bytes())
    assert verify(proof_env).returncode == 0
    r = sign(proof_env)
    assert r.returncode != 0
    assert "install.sh differs from scripts/install.sh" in r.stderr


def test_sign_refuses_missing_install_script(proof_env) -> None:
    add_install_scripts(proof_env, None, (ROOT / "scripts/install.ps1").read_bytes())
    assert verify(proof_env).returncode == 0
    r = sign(proof_env)
    assert r.returncode != 0
    assert "install.sh" in r.stderr


def test_sign_accepts_merged_sbom_and_checks_sha256sums(proof_env) -> None:
    add_install_scripts(
        proof_env,
        (ROOT / "scripts/install.sh").read_bytes(),
        (ROOT / "scripts/install.ps1").read_bytes(),
    )
    sbom_bytes = json.dumps({"spdxVersion": "SPDX-2.3", "SPDXID": "SPDXRef-DOCUMENT"}).encode()
    (proof_env["draft"] / "tona-sbom.spdx.json").write_bytes(sbom_bytes)
    existing = (proof_env["draft"] / "SHA256SUMS").read_text(encoding="utf-8").splitlines(keepends=True)
    existing.append(f"{hashlib.sha256(sbom_bytes).hexdigest()}  tona-sbom.spdx.json\n")
    (proof_env["draft"] / "SHA256SUMS").write_text(
        "".join(sorted(existing, key=lambda s: s.split()[1])), encoding="utf-8"
    )
    assert verify(proof_env).returncode == 0
    r = sign(proof_env)
    assert "ok: rebuilt locally" in r.stdout
    assert "FAKE-GH-REACHED-ATTESTATION" in r.stderr


def test_sign_refuses_sbom_missing_from_sha256sums(proof_env) -> None:
    add_install_scripts(
        proof_env,
        (ROOT / "scripts/install.sh").read_bytes(),
        (ROOT / "scripts/install.ps1").read_bytes(),
    )
    (proof_env["draft"] / "tona-sbom.spdx.json").write_text('{"spdxVersion":"SPDX-2.3"}', encoding="utf-8")
    assert verify(proof_env).returncode == 0
    r = sign(proof_env)
    assert r.returncode != 0
    assert "SHA256SUMS does not list exactly the assets" in r.stderr


# Stands in for gh with published releases: mobile ones first, then v0.0.1 with seq 5
FAKE_GH_PUBLISHED = """#!/bin/sh
case "$1 $2" in
"release download")
    tag=$3
    if [ "$tag" = "mobile-v1.0.2" ]; then
        echo "ERROR: tried to download manifest.json from mobile release" >&2
        exit 99
    fi
    if [ "$tag" = "v0.0.1" ] && printf '%s' "$*" | grep -q -- '-O -'; then
        printf '{"seq": 5}\\n'
        exit 0
    fi
    while [ $# -gt 0 ]; do [ "$1" = --dir ] && out=$2; shift; done
    cp "$FAKE_DRAFT"/* "$out"/
    exit 0
    ;;
"attestation verify")
    exit 0
    ;;
"release list")
    printf '[{"tagName":"mobile-v1.0.2"},{"tagName":"mobile-v1.0.1"},{"tagName":"v0.0.1"}]\\n'
    exit 0
    ;;
esac
echo "unexpected gh call: $*" >&2
exit 1
"""


def sign_after_published(p: dict, *seq_args: str) -> subprocess.CompletedProcess:
    assert verify(p).returncode == 0
    gh_path = Path(p["env"]["PATH"].split(":")[0]) / "gh"
    gh_path.write_text(FAKE_GH_PUBLISHED, encoding="utf-8")
    gh_path.chmod(0o755)
    dl = p["tmp"] / "dl-published"
    dl.mkdir()
    script = str(p["repo"] / "scripts/release-sign.sh")
    cmd = ["bash", script, TAG, *seq_args, "--dir", str(dl), "--pubkey", str(p["repo"] / "release/main.pub")]
    return run(cmd, p["env"], cwd=p["repo"])


def test_sign_ignores_mobile_releases_when_checking_prev_seq(proof_env) -> None:
    r = sign_after_published(proof_env, "--seq", "5")
    assert r.returncode != 0
    assert "seq 5 is not greater than the published seq 5" in r.stderr
    assert "mobile release" not in r.stderr


def test_sign_without_seq_takes_the_published_seq_plus_one(proof_env) -> None:
    r = sign_after_published(proof_env)
    assert "seq 6 > 5" in r.stdout, r.stdout + r.stderr


# Stand in for the two signers: each one says that it was asked to sign, and signs nothing
FAKE_YUBIKEY_SIGNER = """import sys

sys.exit("FAKE-YUBIKEY-SIGNER " + " ".join(sys.argv[1:]))
"""
FAKE_MINISIGN_SIGNER = """#!/bin/sh
echo "FAKE-MINISIGN-SIGNER $*" >&2
exit 1
"""


def with_fake_signers(p: dict) -> dict:
    """The signers are fakes and the draft holds a complete manifest, so that step 5 gets as far as signing."""
    create = ["python3", str(ROOT / "scripts/release_manifest.py"), "create", "--dir", str(p["draft"])]
    create += ["--output", str(p["draft"] / "manifest.json"), "--version", "0.0.1", "--seq", "1"]
    create += ["--expires-days", "180", "--source-date-epoch", "1793836800", "--commit", p["commit"]]
    create += ["--changelog", "Release 0.0.1", "--file", "tona-server:bin/tona-server:0755:linux-x86_64"]
    subprocess.run(create, check=True)
    (p["repo"] / "scripts/release_sign_yubikey.py").write_text(FAKE_YUBIKEY_SIGNER, encoding="utf-8")
    minisign = Path(p["env"]["PATH"].split(":")[0]) / "minisign"
    minisign.write_text(FAKE_MINISIGN_SIGNER, encoding="utf-8")
    return p


def test_sign_uses_the_yubikey_for_a_release_by_default(proof_env) -> None:
    r = sign_after_published(with_fake_signers(proof_env))
    assert r.returncode != 0
    assert "signing on the YubiKey" in r.stdout, r.stdout + r.stderr
    assert "FAKE-YUBIKEY-SIGNER sign --pubkey" in r.stderr
    assert "FAKE-MINISIGN-SIGNER" not in r.stderr


def test_sign_uses_a_key_file_only_when_one_is_named(proof_env) -> None:
    key = proof_env["tmp"] / "test.key"
    key.write_text("not a key\n", encoding="utf-8")
    key.chmod(0o600)
    r = sign_after_published(with_fake_signers(proof_env), "--key", str(key))
    assert r.returncode != 0
    assert f"FAKE-MINISIGN-SIGNER -S -s {key} -m manifest.json" in r.stderr, r.stdout + r.stderr
    assert "FAKE-YUBIKEY-SIGNER" not in r.stderr


def test_sign_refuses_the_yubikey_together_with_a_key_file(proof_env) -> None:
    r = sign_after_published(with_fake_signers(proof_env), "--yubikey", "--key", "any.key")
    assert r.returncode != 0
    assert "--yubikey and --key are mutually exclusive" in r.stderr
    assert "FAKE-" not in r.stderr


@pytest.mark.parametrize(
    ("tag", "ok"),
    [
        ("v1.0.0", True),
        ("v1.0.0-rc.1", True),
        ("v1.2.3-rc.12", True),
        ("v1.0.0-rc.0", False),
        ("mobile-v1.0.0", False),
        ("v1.0", False),
    ],
)
def test_check_tag_accepts_rc_tags_and_rejects_invalid(tag: str, ok: bool) -> None:
    r = run(
        ["bash", "-c", 'source "$1" && check_tag "$2"', "_", str(ROOT / "scripts/release-common.sh"), tag],
        dict(os.environ),
    )
    assert (r.returncode == 0) is ok, r.stderr


def test_local_dry_run_allows_missing_install_scripts(proof_env) -> None:
    local_dir = proof_env["tmp"] / "local-dry-run"
    local_dir.mkdir()
    blob = b"tona-installer-bin\n"
    (local_dir / "linux-x86_64-tona").write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    (local_dir / "SHA256SUMS").write_text(f"{sha}  linux-x86_64-tona\n", encoding="utf-8")
    (local_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": "0.0.1",
                "commit": proof_env["commit"],
                "files": [
                    {
                        "asset": "linux-x86_64-tona",
                        "sha256": sha,
                        "size": len(blob),
                        "platform": "linux-x86_64",
                        "role": "installer",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r = run(
        [
            "bash",
            str(proof_env["repo"] / "scripts/release-sign.sh"),
            TAG,
            "--seq",
            "1",
            "--local",
            str(local_dir),
            "--no-builtin-check",
            "--pubkey",
            str(proof_env["repo"] / "release/main.pub"),
        ],
        proof_env["env"],
        cwd=proof_env["repo"],
    )
    assert "missing files" not in r.stderr
    assert "== 5. Manifest and signature" in r.stdout


def test_verify_build_checks_linux_bootstrap_tona_and_lists_cuda_as_attestation_only(proof_env) -> None:
    tona_bytes = b"reproducible-linux-tona\n"
    cuda_bytes = b"cuda-server\n"
    tona_sha = hashlib.sha256(tona_bytes).hexdigest()
    cuda_sha = hashlib.sha256(cuda_bytes).hexdigest()
    local_sums = "".join(sorted([SUMS, f"{tona_sha}  linux-x86_64-tona\n"], key=lambda s: s.split()[1]))
    draft_sums = "".join(
        sorted(
            [SUMS, f"{tona_sha}  linux-x86_64-tona\n", f"{cuda_sha}  linux-x86_64-cuda-tona-server\n"],
            key=lambda s: s.split()[1],
        )
    )
    proof_env["local_sums"].write_text(local_sums, encoding="utf-8")
    (proof_env["draft"] / "SHA256SUMS").write_text(draft_sums, encoding="utf-8")

    ok = verify(proof_env)
    assert ok.returncode == 0, ok.stderr
    assert "linux-x86_64-cuda-tona-server" in ok.stdout
    assert "attestation only" in ok.stdout

    tampered = draft_sums.replace(tona_sha, "1" * 64)
    (proof_env["draft"] / "SHA256SUMS").write_text(tampered, encoding="utf-8")
    bad = verify(proof_env)
    assert bad.returncode != 0
    assert "linux-x86_64-tona" in bad.stderr
    assert not (proof_env["proofs"] / f"{TAG}.proof").exists()
