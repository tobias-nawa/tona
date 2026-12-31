# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for the minimal release bootstrap scripts (scripts/install.sh and scripts/install.ps1)."""

import hashlib
import os
import re
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = ROOT / "scripts/install.sh"
INSTALL_PS1 = ROOT / "scripts/install.ps1"


def write_exec(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def make_fake_uname(fake_bin: Path, sys_name: str = "Linux", machine: str = "x86_64") -> None:
    write_exec(
        fake_bin / "uname",
        f'#!/bin/sh\ncase "$1" in -s) echo {sys_name} ;; -m) echo {machine} ;; *) echo {sys_name} ;; esac\n',
    )


def make_fake_curl(
    fake_bin: Path,
    log: Path,
    payload: bytes,
    sums_text: str,
) -> None:
    payload_file = fake_bin.parent / "payload.bin"
    sums_file = fake_bin.parent / "SHA256SUMS.src"
    payload_file.write_bytes(payload)
    sums_file.write_text(sums_text, encoding="utf-8")

    write_exec(
        fake_bin / "curl",
        "#!/bin/sh\n"
        'out=""\n'
        'url=""\n'
        'proto=""\n'
        "tls12=0\n"
        "while [ $# -gt 0 ]; do\n"
        '  case "$1" in\n'
        '    -o) out="$2"; shift 2 ;;\n'
        '    --proto) proto="$2"; shift 2 ;;\n'
        "    --tlsv1.2) tls12=1; shift ;;\n"
        "    -*) shift ;;\n"
        '    *) url="$1"; shift ;;\n'
        "  esac\n"
        "done\n"
        'if [ "$proto" != "=https" ] || [ "$tls12" != 1 ]; then\n'
        '  echo "curl missing HTTPS/TLS1.2 guard" >&2\n'
        "  exit 99\n"
        "fi\n"
        f'printf "url=%s\\n" "$url" >> "{log}"\n'
        'case "$url" in\n'
        f'  */SHA256SUMS) cp "{sums_file}" "$out" ;;\n'
        f'  *) cp "{payload_file}" "$out" ;;\n'
        "esac\n",
    )


def test_install_sh_syntax() -> None:
    r = subprocess.run(["sh", "-n", str(INSTALL_SH)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize(
    ("cli_args", "expected_ran"),
    [
        (["--yes"], "ran:setup --yes"),
        (["setup", "--yes"], "ran:setup --yes"),
        ([], "ran:setup"),
    ],
)
def test_install_sh_downloads_verifies_runs_and_cleans_up(
    tmp_path: Path, cli_args: list[str], expected_ran: str
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "run.log"
    tmp_root = tmp_path / "tmp"
    tmp_root.mkdir()

    payload = f'#!/bin/sh\nprintf "ran:%s\\n" "$*" >> "{log}"\n'.encode()
    digest = hashlib.sha256(payload).hexdigest()

    make_fake_uname(fake_bin)
    make_fake_curl(fake_bin, log, payload, f"{digest}  linux-x86_64-tona\n")

    env = {"PATH": f"{fake_bin}:{os.environ['PATH']}", "TMPDIR": str(tmp_root), "TONA_VERSION": "v1.2.3"}
    r = subprocess.run(
        ["sh", str(INSTALL_SH), *cli_args],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [
        "url=https://github.com/tobias-nawa/tona/releases/download/v1.2.3/SHA256SUMS",
        "url=https://github.com/tobias-nawa/tona/releases/download/v1.2.3/linux-x86_64-tona",
        expected_ran,
    ]
    assert list(tmp_root.iterdir()) == [], "temporary directory must be removed after setup exits"


def test_install_sh_supports_latest_and_prerelease_versions(tmp_path: Path) -> None:
    for version, expected_prefix in [
        ("latest", "https://github.com/tobias-nawa/tona/releases/latest/download"),
        ("v1.0.0-rc.1", "https://github.com/tobias-nawa/tona/releases/download/v1.0.0-rc.1"),
    ]:
        case_dir = tmp_path / version
        fake_bin = case_dir / "bin"
        fake_bin.mkdir(parents=True)
        log = case_dir / "run.log"
        tmp_root = case_dir / "tmp"
        tmp_root.mkdir()

        payload = f'#!/bin/sh\nprintf "ran\\n" >> "{log}"\n'.encode()
        digest = hashlib.sha256(payload).hexdigest()
        make_fake_uname(fake_bin)
        make_fake_curl(fake_bin, log, payload, f"{digest}  linux-x86_64-tona\n")

        r = subprocess.run(
            ["sh", str(INSTALL_SH)],
            env={"PATH": f"{fake_bin}:{os.environ['PATH']}", "TMPDIR": str(tmp_root), "TONA_VERSION": version},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 0, r.stderr
        lines = log.read_text(encoding="utf-8").splitlines()
        assert lines[0] == f"url={expected_prefix}/SHA256SUMS"
        assert lines[1] == f"url={expected_prefix}/linux-x86_64-tona"
        assert lines[2] == "ran"


def test_install_sh_rejects_checksum_mismatch_and_missing_entry(tmp_path: Path) -> None:
    for case_name, sums_text, expected_err in [
        ("mismatch", f"{'0' * 64}  linux-x86_64-tona\n", "SHA-256 mismatch"),
        ("missing", f"{'a' * 64}  other-asset\n", "not found in SHA256SUMS"),
    ]:
        case_dir = tmp_path / case_name
        fake_bin = case_dir / "bin"
        fake_bin.mkdir(parents=True)
        log = case_dir / "run.log"
        tmp_root = case_dir / "tmp"
        tmp_root.mkdir()

        payload = f'#!/bin/sh\nprintf "ran\\n" >> "{log}"\n'.encode()
        make_fake_uname(fake_bin)
        make_fake_curl(fake_bin, log, payload, sums_text)

        r = subprocess.run(
            ["sh", str(INSTALL_SH)],
            env={"PATH": f"{fake_bin}:{os.environ['PATH']}", "TMPDIR": str(tmp_root)},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode != 0
        assert expected_err in r.stderr
        assert "ran" not in log.read_text(encoding="utf-8")
        assert list(tmp_root.iterdir()) == []


def test_install_sh_macos_verifies_codesign_before_execution(tmp_path: Path) -> None:
    for should_pass in (True, False):
        case_dir = tmp_path / ("ok" if should_pass else "fail")
        fake_bin = case_dir / "bin"
        fake_bin.mkdir(parents=True)
        log = case_dir / "run.log"
        tmp_root = case_dir / "tmp"
        tmp_root.mkdir()

        payload = f'#!/bin/sh\nprintf "ran\\n" >> "{log}"\n'.encode()
        digest = hashlib.sha256(payload).hexdigest()
        make_fake_uname(fake_bin, "Darwin", "arm64")
        make_fake_curl(fake_bin, log, payload, f"{digest}  macos-arm64-tona\n")
        exit_code = 0 if should_pass else 1
        # Like codesign(1): a -R argument without a leading "=" names a requirement file.
        req_check = 'case "$4" in =*) ;; *) echo "$4: No such file or directory" >&2; exit 1;; esac\n'
        script = f'#!/bin/sh\nprintf "codesign:%s\\n" "$*" >> "{log}"\n{req_check}exit {exit_code}\n'
        write_exec(fake_bin / "codesign", script)

        r = subprocess.run(
            ["sh", str(INSTALL_SH)],
            env={"PATH": f"{fake_bin}:{os.environ['PATH']}", "TMPDIR": str(tmp_root)},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        lines = log.read_text(encoding="utf-8").splitlines()
        cs_lines = [line for line in lines if line.startswith("codesign:")]
        assert len(cs_lines) == 1
        assert cs_lines[0].startswith("codesign:--verify --strict -R =anchor apple generic ")
        assert "1.2.840.113635.100.6.2.6" in cs_lines[0]
        assert "1.2.840.113635.100.6.1.13" in cs_lines[0]
        assert 'certificate leaf[subject.O] = "Tobias Nawa"' in cs_lines[0]
        if should_pass:
            assert r.returncode == 0, r.stderr
            assert "ran" in lines
        else:
            assert r.returncode != 0
            assert "code signature verification failed" in r.stderr
            assert "ran" not in lines
        assert list(tmp_root.iterdir()) == []


def test_install_sh_macos_custom_repo_uses_unpinned_codesign(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "run.log"
    tmp_root = tmp_path / "tmp"
    tmp_root.mkdir()

    payload = f'#!/bin/sh\nprintf "ran\\n" >> "{log}"\n'.encode()
    digest = hashlib.sha256(payload).hexdigest()
    write_exec(
        fake_bin / "uname",
        '#!/bin/sh\ncase "$1" in -s) echo Darwin ;; -m) echo arm64 ;; *) echo Darwin ;; esac\n',
    )
    make_fake_curl(fake_bin, log, payload, f"{digest}  macos-arm64-tona\n")
    write_exec(fake_bin / "codesign", f'#!/bin/sh\nprintf "codesign:%s\\n" "$*" >> "{log}"\n')

    r = subprocess.run(
        ["sh", str(INSTALL_SH)],
        env={
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "TMPDIR": str(tmp_root),
            "TONA_RELEASE_REPO": "other/fork",
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    cs_lines = [line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("codesign:")]
    assert len(cs_lines) == 1
    assert " -R " not in cs_lines[0]


@pytest.mark.parametrize(
    "bad_repo",
    [
        "tobias-nawa",
        "tobias-nawa/tona/extra",
        "../evil",
        "evil/..",
        "tobias-nawa/tona?x=1",
        "tobias-nawa/tona#frag",
        "tobias-nawa/tona\nevil/repo",
    ],
)
def test_install_sh_rejects_invalid_repo(tmp_path: Path, bad_repo: str) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    write_exec(fake_bin / "curl", "#!/bin/sh\necho curl should not run >&2\nexit 99\n")
    r = subprocess.run(
        ["sh", str(INSTALL_SH)],
        env={"PATH": f"{fake_bin}:{os.environ['PATH']}", "TONA_RELEASE_REPO": bad_repo},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode != 0
    assert "invalid TONA_RELEASE_REPO" in r.stderr


@pytest.mark.parametrize(
    "bad_version",
    [
        "1.2.3",
        "v1.2",
        "v1.2.3/../../evil",
        "v1.2.3?x=1",
        "v1.2.3..1",
        "latest/extra",
        "v1.2.3\nv1.2.4",
    ],
)
def test_install_sh_rejects_invalid_version(tmp_path: Path, bad_version: str) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    write_exec(fake_bin / "curl", "#!/bin/sh\necho curl should not run >&2\nexit 99\n")
    r = subprocess.run(
        ["sh", str(INSTALL_SH)],
        env={"PATH": f"{fake_bin}:{os.environ['PATH']}", "TONA_VERSION": bad_version},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode != 0
    assert "invalid TONA_VERSION" in r.stderr


def test_install_sh_rejects_unsupported_platform(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    write_exec(
        fake_bin / "uname",
        '#!/bin/sh\ncase "$1" in -s) echo Linux ;; -m) echo aarch64 ;; *) echo Linux ;; esac\n',
    )
    r = subprocess.run(
        ["sh", str(INSTALL_SH)],
        env={"PATH": f"{fake_bin}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode != 0
    assert "unsupported platform (Linux aarch64)" in r.stderr


def test_install_sh_wsl_missing_dxg_fails_with_hint(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    make_fake_uname(fake_bin)
    write_exec(fake_bin / "curl", "#!/bin/sh\necho curl should not run >&2\nexit 99\n")
    proc_ver = tmp_path / "proc_version"
    proc_ver.write_text("Linux version 6.6.36.3-microsoft-standard-WSL2\n", encoding="utf-8")

    r = subprocess.run(
        ["sh", str(INSTALL_SH), "--wsl"],
        env={
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "TONA_PROC_VERSION": str(proc_ver),
            "TONA_DXG_DEV": str(tmp_path / "missing-dxg"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode != 0
    assert "WSL2 support is experimental" in r.stderr
    assert "/dev/dxg not found" in r.stderr
    assert "wsl --update" in r.stderr


def test_install_sh_wsl_flag_cuda_strips_flag_and_runs(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "run.log"
    tmp_root = tmp_path / "tmp"
    tmp_root.mkdir()
    dxg = tmp_path / "dxg"
    dxg.write_text("", encoding="utf-8")
    wsl_lib = tmp_path / "wsl_lib"
    wsl_lib.mkdir()
    (wsl_lib / "libcuda.so.1").write_text("", encoding="utf-8")
    proc_ver = tmp_path / "proc_version"
    proc_ver.write_text("Linux version 6.12.0-native\n", encoding="utf-8")

    payload = f'#!/bin/sh\nprintf "ran:%s\\n" "$*" >> "{log}"\n'.encode()
    digest = hashlib.sha256(payload).hexdigest()
    make_fake_uname(fake_bin)
    write_exec(fake_bin / "ldconfig", "#!/bin/sh\nexit 0\n")
    make_fake_curl(fake_bin, log, payload, f"{digest}  linux-x86_64-tona\n")

    r = subprocess.run(
        ["sh", str(INSTALL_SH), "--wsl", "--yes"],
        env={
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "TMPDIR": str(tmp_root),
            "TONA_VERSION": "v1.2.3",
            "TONA_PROC_VERSION": str(proc_ver),
            "TONA_DXG_DEV": str(dxg),
            "TONA_WSL_LIB_DIR": str(wsl_lib),
            "TONA_ROCM_DIR": str(tmp_path / "no-rocm"),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "WSL2 support is experimental" in r.stderr
    assert "detected NVIDIA CUDA runtime in WSL2" in r.stderr
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[-1] == "ran:setup --yes"
    assert list(tmp_root.iterdir()) == []


def test_install_sh_wsl_autodetect_rocm_and_darwin_rejection(tmp_path: Path, path_without) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "run.log"
    tmp_root = tmp_path / "tmp"
    tmp_root.mkdir()
    dxg = tmp_path / "dxg"
    dxg.write_text("", encoding="utf-8")
    rocm = tmp_path / "rocm"
    (rocm / "lib").mkdir(parents=True)
    (rocm / "lib/libhsa-runtime64.so").write_text("", encoding="utf-8")
    proc_ver = tmp_path / "proc_version"
    proc_ver.write_text("Linux version 6.6.36.3-microsoft-standard-WSL2\n", encoding="utf-8")

    payload = f'#!/bin/sh\nprintf "ran\\n" >> "{log}"\n'.encode()
    digest = hashlib.sha256(payload).hexdigest()
    make_fake_uname(fake_bin)
    write_exec(fake_bin / "ldconfig", "#!/bin/sh\nexit 0\n")
    make_fake_curl(fake_bin, log, payload, f"{digest}  linux-x86_64-tona\n")

    r = subprocess.run(
        ["sh", str(INSTALL_SH)],
        env={
            "PATH": f"{fake_bin}:{path_without('nvidia-smi')}",
            "TMPDIR": str(tmp_root),
            "TONA_PROC_VERSION": str(proc_ver),
            "TONA_DXG_DEV": str(dxg),
            "TONA_WSL_LIB_DIR": str(tmp_path / "no-wsl-lib"),
            "TONA_ROCM_DIR": str(rocm),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "WSL2 support is experimental" in r.stderr
    assert "detected AMD ROCm runtime in WSL2" in r.stderr
    assert "ran" in log.read_text(encoding="utf-8").splitlines()

    # --wsl is rejected on macOS
    write_exec(
        fake_bin / "uname",
        '#!/bin/sh\ncase "$1" in -s) echo Darwin ;; -m) echo arm64 ;; *) echo Darwin ;; esac\n',
    )
    r_mac = subprocess.run(
        ["sh", str(INSTALL_SH), "--wsl"],
        env={"PATH": f"{fake_bin}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_mac.returncode != 0
    assert "--wsl is only supported on Linux under WSL2" in r_mac.stderr


def test_install_ps1_safety_validation_and_verification() -> None:
    text = INSTALL_PS1.read_text(encoding="utf-8")
    for token in (
        "PROCESSOR_ARCHITEW6432",
        "windows-x86_64-tona.exe",
        "Tls12",
        "invalid TONA_RELEASE_REPO",
        "invalid TONA_VERSION",
        "SHA256SUMS",
        "$sig.Status -ne 'Valid'",
        "GetNameInfo([System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false)",
        "$rdns -cnotcontains 'CN=Tobias Nawa'",
        "$simpleName -cne 'Tobias Nawa'",
        "$setupArgs[0] -eq 'setup'",
        "Get-Content -LiteralPath $sums",
        "Remove-Item -Recurse -Force -LiteralPath $tmp",
    ):
        assert token in text
    assert "Get-AuthenticodeSignature -FilePath" not in text and "SignerCertificate.Subject -notmatch" not in text

    def signer_ok(formatted_dn: str, simple_name: str) -> bool:
        return "CN=Tobias Nawa" in [line.strip() for line in re.split(r"\r?\n", formatted_dn)] and (
            simple_name == "Tobias Nawa"
        )

    assert signer_ok("CN=Tobias Nawa\r\nO=Tobias Nawa\r\nL=Puchheim\r\nS=Bavaria\r\nC=DE\r\n", "Tobias Nawa")
    assert signer_ok("C=DE\nCN=Tobias Nawa", "Tobias Nawa")
    for bad_dn, bad_simple in (
        ("O=Evil Corp CN=Tobias Nawa\r\nCN=Evil\r\nC=US\r\n", "Evil"),  # whitespace-prefixed RDN spoof
        ('O="Acme, CN=Tobias Nawa, Inc"\r\nCN=Evil\r\n', "Evil"),  # quoted-comma RDN spoof
        ("CN=tobias nawa\r\nO=Evil\r\n", "tobias nawa"),  # wrong case
        ("CN=Tobias Nawa Evil\r\nO=Evil\r\n", "Tobias Nawa Evil"),  # CN suffix spoof
        ("OU=CN=Tobias Nawa\r\nCN=Evil\r\n", "Evil"),  # nested attribute spoof
        ("O=Tobias Nawa\r\nC=DE\r\n", "Tobias Nawa"),  # SimpleName fallback without CN
        ('O="Acme\r\nCN=Tobias Nawa\r\nInc"\r\nCN=Evil\r\n', "Evil"),  # newline-injected RDN spoof
    ):
        assert not signer_ok(bad_dn, bad_simple)
    # Verification must happen before executing the downloaded binary; cleanup before exit propagation.
    assert (
        text.index("Get-FileHash -Algorithm SHA256 -LiteralPath $bin")
        < text.index("Get-AuthenticodeSignature -LiteralPath $bin")
        < text.index("SubjectName.Format($true)")
        < text.index("& $bin setup @setupArgs")
    )
    assert text.index("$ProgressPreference = 'SilentlyContinue'") < text.index("Invoke-WebRequest")
    assert text.index("& $bin setup @setupArgs") < text.index("$LASTEXITCODE") < text.index("if ($rc -ne 0)")
    assert text.index("finally") < text.index("if ($rc -ne 0)")
    assert re.search(r"^\s*exit\b", text, re.MULTILINE) is None
