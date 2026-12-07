# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/release-packaging.py: deterministic Homebrew Tap formula and WinGet manifests from SHA256SUMS."""

import pytest
from conftest import load_script

rp = load_script("scripts/release-packaging.py")

SAMPLE_SUMS = (
    f"{'a' * 64}  macos-arm64-tona\n"
    f"{'b' * 64}  linux-x86_64-cuda-tona\n"
    f"{'c' * 64}  windows-x86_64-tona.exe\n"
    f"{'d' * 64}  install.sh\n"
)


def test_generates_homebrew_and_winget(tmp_path):
    sums_file = tmp_path / "SHA256SUMS"
    sums_file.write_text(SAMPLE_SUMS, encoding="utf-8")
    out = tmp_path / "pkg"
    written = rp.write_all("1.0.0", sums_file, out)
    assert len(written) == 4

    formula = (out / "homebrew" / "Formula" / "tona.rb").read_text(encoding="utf-8")
    assert 'version "1.0.0"' in formula
    assert f'sha256 "{"a" * 64}"' in formula
    assert f'sha256 "{"b" * 64}"' in formula
    assert "using: :nounzip" in formula
    assert "generate_completions_from_executable" in formula
    assert "releases/download/v1.0.0/macos-arm64-tona" in formula
    assert "releases/download/v1.0.0/linux-x86_64-cuda-tona" in formula

    wdir = out / "winget" / "manifests" / "t" / "tobias-nawa" / "tona" / "1.0.0"
    version_yml = (wdir / "tobias-nawa.tona.yaml").read_text(encoding="utf-8")
    installer_yml = (wdir / "tobias-nawa.tona.installer.yaml").read_text(encoding="utf-8")
    locale_yml = (wdir / "tobias-nawa.tona.locale.en-US.yaml").read_text(encoding="utf-8")
    assert "PackageVersion: 1.0.0" in version_yml
    assert "InstallerType: portable" in installer_yml
    assert f"InstallerSha256: {'C' * 64}" in installer_yml
    assert "releases/download/v1.0.0/windows-x86_64-tona.exe" in installer_yml
    assert "License: MIT" in locale_yml
    assert "ReleaseNotesUrl: https://github.com/tobias-nawa/tona/releases/tag/v1.0.0" in locale_yml


def test_rejects_bad_version_or_missing_assets(tmp_path):
    sums_file = tmp_path / "SHA256SUMS"
    sums_file.write_text(SAMPLE_SUMS, encoding="utf-8")
    with pytest.raises(rp.PackagingError, match=r"not X\.Y\.Z"):
        rp.write_all("v1.0.0", sums_file, tmp_path / "out")

    incomplete = tmp_path / "INCOMPLETE"
    incomplete.write_text(f"{'a' * 64}  macos-arm64-tona\n", encoding="utf-8")
    with pytest.raises(rp.PackagingError, match="linux-x86_64-cuda-tona"):
        rp.write_all("1.0.0", incomplete, tmp_path / "out2")

    bad_hash = tmp_path / "BAD"
    bad_hash.write_text("not-a-sha  macos-arm64-tona\n", encoding="utf-8")
    with pytest.raises(rp.PackagingError, match="invalid SHA-256"):
        rp.write_all("1.0.0", bad_hash, tmp_path / "out3")


def test_cli_exit_codes(tmp_path, capsys):
    sums_file = tmp_path / "SHA256SUMS"
    sums_file.write_text(SAMPLE_SUMS, encoding="utf-8")
    assert rp.main(["--version", "1.0.0", "--sums", str(sums_file), "--out", str(tmp_path / "out")]) == 0
    assert "tona.rb" in capsys.readouterr().out
    assert rp.main(["--version", "bad", "--sums", str(sums_file), "--out", str(tmp_path / "out2")]) == 1
    assert "release-packaging:" in capsys.readouterr().err
