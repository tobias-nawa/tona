# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Checks for the decoupled mobile release workflow (.github/workflows/release-mobile.yml)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/release-mobile.yml"

IOS_SECRETS = (
    "APPLE_DEVELOPMENT_TEAM",
    "ASC_KEY_ID",
    "ASC_ISSUER_ID",
    "ASC_PRIVATE_KEY",
)

ANDROID_KEYSTORE_SECRETS = (
    "ANDROID_KEYSTORE_BASE64",
    "ANDROID_KEYSTORE_PASSWORD",
    "ANDROID_KEY_ALIAS",
    "ANDROID_KEY_PASSWORD",
)

PLAY_OIDC_SECRETS = (
    "GCP_WORKLOAD_IDENTITY_PROVIDER",
    "GCP_SERVICE_ACCOUNT",
)


def _extract_job(job: str) -> str:
    text = WORKFLOW.read_text(encoding="utf-8")
    match = re.search(rf"^  {re.escape(job)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text, re.MULTILINE | re.DOTALL)
    assert match, f"job {job!r} not found in {WORKFLOW}"
    return match.group(1)


def test_mobile_workflow_triggers_and_least_privilege_permissions() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "tags: ['mobile-v*']" in text
    assert "workflow_dispatch:" in text
    for field in ("version:", "upload_stores:", "dry_run:"):
        assert f"      {field}" in text
    assert "\npermissions: {}\n" in text

    preflight = _extract_job("preflight")
    ios_job = _extract_job("release-ios")
    android_job = _extract_job("release-android")
    draft_job = _extract_job("draft-release")

    # id-token: write must live only on release-android (Play OIDC + attestations).
    assert "id-token:" not in preflight
    assert "id-token:" not in ios_job
    assert "id-token:" not in draft_job
    assert "id-token: write" in android_job
    assert "attestations: write" in android_job

    # Only draft-release has contents: write and runs with no checkout.
    assert "contents: write" not in preflight
    assert "contents: write" not in ios_job
    assert "contents: write" not in android_job
    assert "contents: write" in draft_job
    assert "actions/checkout" not in draft_job


def test_mobile_preflight_validates_tag_and_project_versions() -> None:
    preflight = _extract_job("preflight")
    assert "runs-on: ubuntu-24.04" in preflight
    assert "mobile/ios/project.yml" in preflight
    assert "MARKETING_VERSION" in preflight
    assert "mobile/android/app/build.gradle.kts" in preflight
    assert "versionName" in preflight
    assert "mobile-v" in preflight
    assert "-rc." in preflight


def test_mobile_ios_job_uses_cloud_signing_and_cleans_up_key() -> None:
    ios_job = _extract_job("release-ios")
    assert "runs-on: macos-15" in ios_job
    assert "    environment: mobile-release\n" in ios_job
    assert "xcode-select" in ios_job
    assert "-ge 26" in ios_job
    assert "-lt 26" in ios_job
    assert "swift test" in ios_job
    for secret in IOS_SECRETS:
        assert f"secrets.{secret}" in ios_job
    assert "AuthKey_${ASC_KEY_ID}.p8" in ios_job
    assert "chmod 600" in ios_job
    assert "if: always()" in ios_job
    assert "scripts/ios-testflight.sh" in ios_job
    assert "--unsigned" in ios_job
    assert "ITSAppUsesNonExemptEncryption" in ios_job
    assert "ios-archive-summary" in ios_job

    script = (ROOT / "scripts/ios-testflight.sh").read_text(encoding="utf-8")
    assert "-allowProvisioningUpdates" in script
    assert "-authenticationKeyPath" in script
    assert "-authenticationKeyID" in script
    assert "-authenticationKeyIssuerID" in script
    assert "CODE_SIGN_STYLE=Automatic" in script
    assert "--unsigned" in script


def test_mobile_android_job_builds_signs_attests_and_uploads_via_oidc() -> None:
    android_job = _extract_job("release-android")
    assert "runs-on: ubuntu-24.04" in android_job
    assert "    environment: mobile-release\n" in android_job
    assert "./gradlew testDebugUnitTest --no-daemon" in android_job
    assert "./gradlew bundleRelease --no-daemon" in android_job
    assert "./gradlew assembleRelease --no-daemon" in android_job
    assert "platforms;android-36" in android_job
    assert "build-tools;36.0.0" in android_job
    assert 'zipalign" -c -P 16 -v 4' in android_job
    assert "MIN_ALIGN = 16384" in android_job
    for secret in ANDROID_KEYSTORE_SECRETS + PLAY_OIDC_SECRETS:
        assert f"secrets.{secret}" in android_job
    assert "jarsigner -verify -verbose -certs" in android_job
    assert "jarsigner -verify -strict" not in android_job
    assert not re.search(r"jarsigner\b[^\n]*-strict\b", android_job)
    assert "^jar verified\\." in android_job
    assert "contains unsigned entries" in android_job
    assert "keytool -printcert -jarfile" in android_job
    assert "keytool -list -v -keystore" in android_job
    assert "-storepass:env ANDROID_KEYSTORE_PASSWORD" in android_job
    assert '-storepass "$ANDROID_KEYSTORE_PASSWORD"' not in android_job
    assert 'aab_sha256" != "$ks_sha256"' in android_job
    assert "apksigner" in android_job
    assert "tona-${VERSION}-android-universal.apk" in android_job
    assert "google-github-actions/auth@" in android_job
    assert "https://www.googleapis.com/auth/androidpublisher" in android_job
    assert "scripts/play-upload.py" in android_job
    assert "--track internal" in android_job
    assert "actions/attest@" in android_job
    assert "actions/attest-sbom@" in android_job
    assert "tona-mobile-v${VERSION}-sbom.spdx.json" in android_job
    assert "if: always()" in android_job


def test_mobile_draft_release_creates_non_latest_draft_with_sums_and_sbom() -> None:
    draft_job = _extract_job("draft-release")
    assert "needs: [preflight, release-ios, release-android]" in draft_job
    assert "if: startsWith(github.ref, 'refs/tags/mobile-v')" in draft_job
    assert "tona-${VERSION}-android-universal.apk" in draft_job
    assert "tona-mobile-v${VERSION}-sbom.spdx.json" in draft_job
    assert "SHA256SUMS" in draft_job
    assert "--draft" in draft_job
    assert "--latest=false" in draft_job
    assert "--verify-tag" in draft_job
