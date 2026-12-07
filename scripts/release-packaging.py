#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Generate Homebrew Tap formula and WinGet manifests from a release SHA256SUMS file.

    scripts/release-packaging.py --version X.Y.Z --sums path/to/SHA256SUMS --out dir

Outputs:
    <out>/homebrew/Formula/tona.rb
    <out>/winget/manifests/t/tobias-nawa/tona/<version>/tobias-nawa.tona.yaml
    <out>/winget/manifests/t/tobias-nawa/tona/<version>/tobias-nawa.tona.installer.yaml
    <out>/winget/manifests/t/tobias-nawa/tona/<version>/tobias-nawa.tona.locale.en-US.yaml
"""

import argparse
import re
import sys
from pathlib import Path

VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ASSET_MACOS = "macos-arm64-tona"
ASSET_LINUX = "linux-x86_64-cuda-tona"
ASSET_WINDOWS = "windows-x86_64-tona.exe"
WINGET_SCHEMA = "1.10.0"


class PackagingError(Exception):
    pass


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse a `sha256sum` file into `{filename: lowercase_hex}`."""
    sums: dict[str, str] = {}
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise PackagingError(f"SHA256SUMS:{line_no}: expected '<sha256>  <name>'")
        digest, name = parts[0].lower(), parts[1].lstrip("*").strip()
        if not SHA256_RE.fullmatch(digest):
            raise PackagingError(f"SHA256SUMS:{line_no}: invalid SHA-256 digest {parts[0]!r}")
        sums[name] = digest
    return sums


def require_asset(sums: dict[str, str], name: str) -> str:
    if name not in sums:
        raise PackagingError(f"SHA256SUMS is missing required asset {name!r}")
    return sums[name]


def render_homebrew(version: str, repo: str, sums: dict[str, str]) -> str:
    mac_sha = require_asset(sums, ASSET_MACOS)
    lin_sha = require_asset(sums, ASSET_LINUX)
    base = f"https://github.com/{repo}/releases/download/v{version}"
    return f"""class Tona < Formula
  desc "Local AI assistant for desktop GPUs and Apple silicon"
  homepage "https://github.com/{repo}"
  version "{version}"
  license "MIT"

  on_macos do
    on_arm do
      url "{base}/{ASSET_MACOS}", using: :nounzip
      sha256 "{mac_sha}"
    end
  end

  on_linux do
    on_intel do
      url "{base}/{ASSET_LINUX}", using: :nounzip
      sha256 "{lin_sha}"
    end
  end

  def install
    asset = OS.mac? ? "{ASSET_MACOS}" : "{ASSET_LINUX}"
    bin.install asset => "tona"
    chmod 0755, bin/"tona"
    generate_completions_from_executable(bin/"tona", "completions", shells: [:bash, :zsh, :fish])
  end

  def caveats
    <<~EOS
      Run `tona setup` (or simply `tona`) to verify your GPU, install the signed
      server runtime into ~/.local/share/tona, and download your chosen models.
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/tona --version")
    assert_match "complete -F _tona_completions tona", shell_output("#{{bin}}/tona completions bash")
  end
end
"""


def render_winget(version: str, repo: str, sums: dict[str, str]) -> dict[str, str]:
    win_sha = require_asset(sums, ASSET_WINDOWS).upper()
    pkg_id = "tobias-nawa.tona"
    url = f"https://github.com/{repo}/releases/download/v{version}/{ASSET_WINDOWS}"
    version_yaml = (
        f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.{WINGET_SCHEMA}.schema.json\n"
        f"PackageIdentifier: {pkg_id}\n"
        f"PackageVersion: {version}\n"
        "DefaultLocale: en-US\n"
        "ManifestType: version\n"
        f"ManifestVersion: {WINGET_SCHEMA}\n"
    )
    installer_yaml = (
        f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.{WINGET_SCHEMA}.schema.json\n"
        f"PackageIdentifier: {pkg_id}\n"
        f"PackageVersion: {version}\n"
        "InstallerType: portable\n"
        "Commands:\n"
        "  - tona\n"
        "Installers:\n"
        "  - Architecture: x64\n"
        f"    InstallerUrl: {url}\n"
        f"    InstallerSha256: {win_sha}\n"
        "ManifestType: installer\n"
        f"ManifestVersion: {WINGET_SCHEMA}\n"
    )
    locale_yaml = (
        f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.{WINGET_SCHEMA}.schema.json\n"
        f"PackageIdentifier: {pkg_id}\n"
        f"PackageVersion: {version}\n"
        "PackageLocale: en-US\n"
        "Publisher: Tobias Nawa\n"
        f"PublisherUrl: https://github.com/{repo.split('/', maxsplit=1)[0]}\n"
        f"PublisherSupportUrl: https://github.com/{repo}/issues\n"
        "PackageName: Tona\n"
        f"PackageUrl: https://github.com/{repo}\n"
        "License: MIT\n"
        f"LicenseUrl: https://github.com/{repo}/blob/main/LICENSE\n"
        "ShortDescription: Local AI assistant for desktop GPUs with OpenAI and Anthropic APIs.\n"
        "Moniker: tona\n"
        "Tags:\n"
        "  - ai\n"
        "  - anthropic\n"
        "  - coding-agent\n"
        "  - cuda\n"
        "  - llm\n"
        "  - local-ai\n"
        "  - openai\n"
        f"ReleaseNotesUrl: https://github.com/{repo}/releases/tag/v{version}\n"
        "ManifestType: defaultLocale\n"
        f"ManifestVersion: {WINGET_SCHEMA}\n"
    )
    return {
        f"{pkg_id}.yaml": version_yaml,
        f"{pkg_id}.installer.yaml": installer_yaml,
        f"{pkg_id}.locale.en-US.yaml": locale_yaml,
    }


def write_all(version: str, sums_path: Path, out_dir: Path, repo: str = "tobias-nawa/tona") -> list[Path]:
    if not VERSION_RE.fullmatch(version):
        raise PackagingError(f"version {version!r} is not X.Y.Z")
    sums = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    written: list[Path] = []

    formula = out_dir / "homebrew" / "Formula" / "tona.rb"
    formula.parent.mkdir(parents=True, exist_ok=True)
    formula.write_text(render_homebrew(version, repo, sums), encoding="utf-8")
    written.append(formula)

    winget_dir = out_dir / "winget" / "manifests" / "t" / "tobias-nawa" / "tona" / version
    winget_dir.mkdir(parents=True, exist_ok=True)
    for name, content in render_winget(version, repo, sums).items():
        path = winget_dir / name
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="Release version X.Y.Z")
    parser.add_argument("--sums", required=True, type=Path, help="Path to release SHA256SUMS")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--repo", default="tobias-nawa/tona", help="GitHub owner/repo")
    args = parser.parse_args(argv)
    try:
        written = write_all(args.version, args.sums, args.out, args.repo)
    except (PackagingError, OSError) as error:
        print(f"release-packaging: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
