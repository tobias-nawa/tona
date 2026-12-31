# Code signing policy

How official Tona releases are built, signed, verified, and revoked.

## Purpose and scope

Official release assets published on GitHub Releases are protected as follows:

| Platform | Signed artifacts | Signing method | Status |
|---|---|---|---|
| All platforms | `manifest.json` (covers every desktop asset's size and SHA-256), `SHA256SUMS`, `tona-sbom.spdx.json`, and all release assets | Offline minisign on YubiKey 5 PIV Ed25519 hardware tokens (`release/main.pub`, backup `release/backup.pub`) and GitHub build and SBOM attestations (`actions/attest`, `actions/attest-sbom`) | Active |
| macOS (`macos-arm64-*`) | `tona`, `tona-server`, `tona-app`, `tona-agent`, `tona-parse`, `libpdfium.dylib` | Apple Developer ID Application signing and Apple notarization | Active |
| Windows (`windows-x86_64-*`, `windows-x86_64-cuda-*`, `windows-x86_64-hip-*`) | `tona.exe`, `tona-server.exe`, `tona-app.exe`, `tona-agent.exe`, `tona-parse.exe`, `pdfium.dll`, and `libomp.dll` (HIP) | Authenticode via Microsoft [Azure Artifact Signing](https://learn.microsoft.com/azure/artifact-signing/) (`CN=Tobias Nawa, O=Tobias Nawa, L=Puchheim, S=Bavaria, C=DE`, RFC 3161 timestamped) | Active |
| iOS / iPadOS (`mobile-v*`) | TestFlight / App Store `.xcarchive` | Apple App Store Connect API automatic cloud signing in the protected `mobile-release` environment (`APPLE_DEVELOPMENT_TEAM`, `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_PRIVATE_KEY`; zero `.p12` or `.mobileprovision` files in CI) | Active |
| Android (`mobile-v*`) | Google Play `.aab` and GitHub sideload `tona-<version>-android-universal.apk` | APK Signature Scheme v2/v3 upload keystore in the protected `mobile-release` environment (`ANDROID_KEYSTORE_BASE64`, `ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS`, `ANDROID_KEY_PASSWORD`; verified with `jarsigner -verify` and `apksigner verify`), keyless Google Play Internal Testing upload via GCP OIDC (`GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT`), `SHA256SUMS`, `tona-mobile-v<version>-sbom.spdx.json`, and GitHub build and SBOM attestations | Active |

Third-party system and GPU driver DLLs on Windows (`nvcuda.dll`, `amdhip64_7.dll`) are not shipped, and no Visual C++ Redistributable DLL is required or imported. The C runtime (`/MT`), OpenSSL, and the NVIDIA CUDA runtime (`cudart_static.lib`, under NVIDIA CUDA Toolkit EULA Attachment A) are statically linked. All three Windows variants ship pinned `pdfium.dll` next to `tona-parse.exe` (Authenticode-signed), and the Windows HIP build additionally ships upstream LLVM `libomp.dll` (Apache-2.0 with LLVM exception, Authenticode-signed) built with the static C runtime. Every shipped binary's runtime imports are checked during the release build (`scripts/release_imports.py`, `scripts/release_needed.py`).

## Build provenance

- Official desktop and engine release artifacts are built exclusively on GitHub-hosted runners from signed `v*` tags via [.github/workflows/release.yml](.github/workflows/release.yml).
- Official mobile companion releases (iOS TestFlight, Google Play `.aab`, and Android sideload `tona-<version>-android-universal.apk`) are built exclusively on GitHub-hosted runners from signed `mobile-v*` tags via [.github/workflows/release-mobile.yml](.github/workflows/release-mobile.yml).
- All GitHub Actions are pinned to full commit SHAs.
- GitHub immutable releases are enabled. Creating `v*` and `mobile-v*` tags is restricted to repository administrators.
- All six desktop build jobs (`build-linux-hip`, `build-linux-cuda`, `build-macos-metal`, `build-windows-cpu`, `build-windows-cuda`, and `build-windows-hip`) run in the protected GitHub `release` environment with a `v*` deployment tag rule; the macOS and Windows signing jobs fail closed if signing credentials are absent, while the Linux jobs reference no signing secrets.
- The `release-ios` and `release-android` jobs run in the protected GitHub `mobile-release` environment with a `mobile-v*` deployment tag rule and fail closed on partial credentials or missing signing secrets on tagged releases.
- Linux binaries are locally rebuilt and SHA-256 verified against the CI draft before signing (`scripts/release-verify-build.sh`).
- No developer-built local binaries are signed or published.

Release procedure and manual verification commands: [docs/maintain/release.md](docs/maintain/release.md) and [docs/maintain/mobile-stores.md](docs/maintain/mobile-stores.md).

## Team roles and review

- **Maintainer, approver, and committer:** Tobias Nawa (`@tobias-nawa`). Multi-factor authentication (MFA) is enforced on GitHub and all signing accounts.
- **Contributions:** All changes enter `main` through pull requests with required CI gates (`check-ok`, `tests-ok`, `pr-meta-ok`, `maintainer-verify`, and CodeQL).
- **Workflow approval and ownership:** Workflows from outside contributors require maintainer approval before running. Sensitive paths (`.github/CODEOWNERS`, workflows, updater, installer, and release scripts) remain maintainer-owned.

## Privacy policy

- **Zero telemetry:** Tona collects no telemetry, analytics, usage metrics, or crash reports. It never sends telemetry or tracking data in the background.
- **100% local inference and data:** Prompts, chats, notes, and local search indexes stay on the user's machine. Both `tona-server` and `tona-app` listen on `127.0.0.1` loopback by default.
- **Optional network calls (user-controlled only):**
  1. **Model downloads:** Downloads from Hugging Face (`huggingface.co`, HTTPS, pinned commit and SHA-256) run only when explicitly requested by the user (`tona setup`, `tona models get`).
  2. **Update checks:** Daily signed checks against GitHub Releases fetch only `manifest.json` and `manifest.json.minisig` with no user identifier and never install without user confirmation. `tona setup` enables daily checks by default; users can opt out via the Finish screen checkbox, `--updates off`, or `c` in `tona` ([docs/use/update.md](docs/use/update.md)).

Full user-facing privacy policy: [PRIVACY.md](PRIVACY.md).

## Compromise and revocation

If a signing key, certificate, or release credential is suspected of compromise:

1. Halt all signing and release publishing immediately.
2. Revoke affected credentials and GitHub Actions `release` and `mobile-release` environment secrets.
3. Request immediate certificate revocation from the issuing authority (Apple Developer or Microsoft Azure Artifact Signing).
4. Rotate the minisign release key using the offline backup key (`release/backup.pub`) as documented in [docs/maintain/release.md](docs/maintain/release.md#replace-the-main-key-lost-leaked-or-old).
5. Publish a GitHub Security Advisory detailing the affected versions, revoked certificates or keys, and user remediation steps.

Security reporting and threat model: [SECURITY.md](SECURITY.md).
