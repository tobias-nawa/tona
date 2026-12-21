# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The Go version of tona-app is one number: toolchain/go.toml (what scripts/go.sh downloads) and app/go.mod."""

import re
import subprocess
import tomllib

from conftest import ROOT


def pin():
    with open(ROOT / "toolchain/go.toml", "rb") as fh:
        return tomllib.load(fh)


def test_go_mod_toolchain_line_equals_the_pin():
    mod = (ROOT / "app/go.mod").read_text(encoding="utf-8")
    toolchain = re.search(r"^toolchain go(\S+)$", mod, re.MULTILINE)
    language = re.search(r"^go (\d+\.\d+)\.\d+$", mod, re.MULTILINE)
    version = pin()["go"]["version"]
    assert toolchain and toolchain.group(1) == version
    assert language and version.startswith(language.group(1) + ".")


def test_every_platform_of_go_sh_has_a_hash():
    version = pin()["go"]["version"]
    archives = set(pin()["go"]["sha256"])
    for system in ("linux-amd64", "linux-arm64", "darwin-amd64", "darwin-arm64"):
        assert f"go{version}.{system}.tar.gz" in archives
    for system in ("windows-amd64", "windows-arm64"):
        assert f"go{version}.{system}.zip" in archives


def _unpack_with(tmp_path, with_bsdtar):
    """Runs unpack_zip of scripts/go.sh in bash on a machine without unzip, with stand-ins for the Windows tools."""
    script = (ROOT / "scripts/go.sh").read_text(encoding="utf-8")
    start = script.index("unpack_zip() {")
    func = script[start : script.index("\n}\n", start) + 3]
    bin_dir, system = tmp_path / "bin", tmp_path / "system"
    bin_dir.mkdir()
    system.mkdir()
    (bin_dir / "cygpath").write_text(
        '#!/bin/sh\n[ "$1" = "-S" ] && echo "' + str(system) + '" && exit 0\necho "W:$2"\n'
    )
    (bin_dir / "powershell.exe").write_text('#!/bin/sh\necho "powershell $*" >> "' + str(tmp_path / "calls") + '"\n')
    if with_bsdtar:
        (system / "tar.exe").write_text('#!/bin/sh\necho "tar $*" >> "' + str(tmp_path / "calls") + '"\n')
    for tool in (*bin_dir.iterdir(), *system.iterdir()):
        tool.chmod(0o755)
    run = subprocess.run(
        ["/bin/bash", "-c", func + "\nunpack_zip /a/go.zip /b/root\n"],
        env={"PATH": str(bin_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    return (tmp_path / "calls").read_text()


def test_go_sh_unpacks_the_windows_archive_with_the_tar_of_windows(tmp_path):
    calls = _unpack_with(tmp_path, with_bsdtar=True)
    assert calls == "tar -xf W:/a/go.zip -C W:/b/root\n"


def test_go_sh_falls_back_to_powershell_without_the_tar_of_windows(tmp_path):
    calls = _unpack_with(tmp_path, with_bsdtar=False)
    # .NET ZipFile needs no console, which a detached session lacks (Expand-Archive draws a progress bar)
    assert calls.startswith("powershell -NoProfile -NonInteractive -Command")
    assert "ZipFile]::ExtractToDirectory" in calls and "Expand-Archive" not in calls
