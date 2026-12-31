# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Checks for release workflow fail-closed macOS signing/notarization and .github/labels.tsv constraints."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MAX_LABEL_DESCRIPTION = 100
MAX_LABELS = 17

MACOS_SIGNING_SECRETS = (
    "APPLE_CERT_P12_BASE64",
    "APPLE_CERT_PASSWORD",
    "APPLE_SIGNING_IDENTITY",
    "APPLE_API_KEY_BASE64",
    "APPLE_API_KEY_ID",
    "APPLE_API_ISSUER_ID",
)

MACOS_RELEASE_BINARIES = (
    "macos-arm64-tona",
    "macos-arm64-tona-server",
    "macos-arm64-tona-app",
    "macos-arm64-tona-agent",
    "macos-arm64-tona-parse",
    "macos-arm64-libpdfium.dylib",
)


def _build_macos_block() -> str:
    text = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    m = re.search(r"^  build-macos-metal:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text, re.MULTILINE | re.DOTALL)
    assert m, "build-macos-metal job not found in .github/workflows/release.yml"
    return m.group(1)


def test_labels_tsv_valid_and_within_github_limits() -> None:
    lines = (ROOT / ".github/labels.tsv").read_text(encoding="utf-8").splitlines()
    labels: list[tuple[str, str, str]] = []
    for lineno, line in enumerate(lines, 1):
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        assert len(parts) == 3, f".github/labels.tsv:{lineno}: expected 3 tab-separated columns"
        name, color, description = parts
        assert name, f".github/labels.tsv:{lineno}: empty label name"
        assert re.fullmatch(r"[0-9a-fA-F]{6}", color), f".github/labels.tsv:{lineno}: invalid hex color {color!r}"
        assert len(description) <= MAX_LABEL_DESCRIPTION, (
            f".github/labels.tsv:{lineno}: description for {name!r} is {len(description)} chars "
            f"(GitHub limit is {MAX_LABEL_DESCRIPTION})"
        )
        labels.append((name, color, description))
    assert labels, ".github/labels.tsv has no labels"
    assert len(labels) <= MAX_LABELS, f".github/labels.tsv has {len(labels)} labels (limit {MAX_LABELS})"


def test_release_workflow_requires_macos_signing_and_notarization() -> None:
    block = _build_macos_block()
    assert "    environment: release\n" in block
    assert "name: Import Apple Developer ID certificate\n" in block
    assert "name: Notarize macOS binaries\n" in block
    assert "(optional)" not in block
    assert "signed=false" not in block
    assert "unset APPLE_SIGNING_IDENTITY" not in block
    assert "skipping notarization" not in block
    assert 'TONA_REQUIRE_SIGNING: "1"' in block
    for secret in MACOS_SIGNING_SECRETS:
        assert f"secrets.{secret}" in block, f"missing secret reference {secret} in build-macos-metal"
        assert f'"${secret}"' in block, f"missing non-empty check for {secret} in build-macos-metal"
    for binary in MACOS_RELEASE_BINARIES:
        assert binary in block, f"missing expected binary {binary} in notarization step"
    assert "--output-format json" in block
    assert '"$status" != "Accepted"' in block


def test_release_build_macos_enforces_require_signing_and_keeps_local_dry_run() -> None:
    text = (ROOT / "scripts/release-build-macos.sh").read_text(encoding="utf-8")
    assert 'TONA_REQUIRE_SIGNING:-0}" = 1' in text
    assert "TONA_REQUIRE_SIGNING=1 requires APPLE_SIGNING_IDENTITY (refusing ad-hoc fallback)" in text
    assert "codesign --force --sign -" in text


def test_release_build_macos_verifies_developer_id_signer_pin() -> None:
    install_sh = (ROOT / "scripts/install.sh").read_text(encoding="utf-8")
    macos_sh = (ROOT / "scripts/release-build-macos.sh").read_text(encoding="utf-8")
    req_match = re.search(r"req='([^']+)'", install_sh)
    assert req_match, "designated requirement req='...' not found in scripts/install.sh"
    req = req_match.group(1)
    assert 'certificate leaf[subject.O] = "Tobias Nawa"' in req
    assert f"req='{req}'" in macos_sh
    assert 'codesign --verify --strict -R "=$req"' in macos_sh


def test_release_build_macos_compiles_and_ships_assets_car() -> None:
    script = (ROOT / "scripts/release-build-macos.sh").read_text(encoding="utf-8")
    assert 'tools/gen_app_icons.py" --appiconset' in script
    assert "xcrun actool" in script
    assert "--app-icon AppIcon" in script
    assert "--minimum-deployment-target 14.0" in script
    assert "--platform macosx" in script
    assert "bin/Assets.car 0644" in script

    block = _build_macos_block()
    assert "xcrun actool --version" in block
    assert "macos-arm64-Assets.car" in block


def test_android_gradle_signing_is_env_driven_and_never_uses_debug_keystore() -> None:
    gradle = (ROOT / "mobile/android/app/build.gradle.kts").read_text(encoding="utf-8")
    for env_var in (
        "TONA_ANDROID_KEYSTORE_PATH",
        "TONA_ANDROID_KEYSTORE_PASSWORD",
        "TONA_ANDROID_KEY_ALIAS",
        "TONA_ANDROID_KEY_PASSWORD",
    ):
        assert f'System.getenv("{env_var}")' in gradle, f"missing env var {env_var} in build.gradle.kts"
    assert "hasAnyReleaseSigningVar && !hasAllReleaseSigningVars" in gradle
    assert 'signingConfig = if (hasAllReleaseSigningVars) signingConfigs.getByName("release") else null' in gradle
    assert 'signingConfigs.getByName("debug")' not in gradle


def test_release_go_builds_drop_the_build_id() -> None:
    # The Go build ID of a cgo binary hashes CGO_CFLAGS, which hold absolute paths: without -buildid= the CI build and
    # the local rebuild of release-verify-build.sh differ (tona-parse, v1.0.0-rc.2).
    scripts = sorted((ROOT / "scripts").glob("release-build*.sh"))
    assert len(scripts) == 4
    for script in scripts:
        flags = re.findall(r'^go_ldflags="([^"]*)"', script.read_text(encoding="utf-8"), re.MULTILINE)
        assert len(flags) == 1 and "-buildid= " in flags[0], script.name
