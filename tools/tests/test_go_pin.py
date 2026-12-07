# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The Go version of tona-app is one number: toolchain/go.toml (what scripts/go.sh downloads) and app/go.mod."""

import re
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
