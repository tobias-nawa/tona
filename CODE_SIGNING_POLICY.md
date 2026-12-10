# Code signing policy

How official Tona releases are built, signed, verified, and revoked.

## Purpose and scope

Official release assets published on GitHub Releases are protected as follows:

| Platform | Signed artifacts | Signing method | Status |
|---|---|---|---|
| All platforms | `manifest.json` (covers every desktop asset's size and SHA-256), `SHA256SUMS`, `tona-sbom.spdx.json`, and all release assets | Offline minisign on YubiKey 5 PIV Ed25519 hardware tokens (`release/main.pub`, backup `release/backup.pub`) and GitHub build and SBOM attestations (`actions/attest`, `actions/attest-sbom`) | Active |
| macOS (`macos-arm64-*`) | `tona`, `tona-server`, `tona-app`, `tona-agent`, `tona-parse`, `libomp.dylib`, `libpdfium.dylib`, `libtranscribe.dylib`, `libggml.dylib`, `libggml-base.dylib`, `libggml-cpu.dylib`, `libggml-metal.dylib` | Apple Developer ID Application signing and Apple notarization | Active |
| Windows (`windows-x86_64-*`, `windows-x86_64-cuda-*`, `windows-x86_64-hip-*`) | `tona.exe`, `tona-server.exe`, `tona-app.exe`, `tona-agent.exe`, `tona-parse.exe`, `pdfium.dll`, `transcribe.dll`, CPU `ggml*.dll`, and `libomp.dll` (HIP) | Authenticode via Microsoft [Azure Artifact Signing](https://learn.microsoft.com/azure/artifact-signing/) (`CN=Tobias Nawa, O=Tobias Nawa, L=Puchheim, S=Bavaria, C=DE`, RFC 3161 timestamped) | Active |
| Android (`tona-android-<version>.apk`) | Standalone companion APK | APK Signature Scheme v2/v3 via maintainer keystore in the protected `release` environment when configured (verified with `apksigner verify`), plus `SHA256SUMS`, SPDX 2.3 SBOM, and GitHub build attestations; ships explicitly as `tona-android-<version>-unsigned.apk` when no keystore is configured (never debug-signed) | Active (optional keystore) |

Third-party system, driver, and Visual C++ Redistributable DLLs on Windows (`nvcuda.dll`, `amdhip64_7.dll`, `vcomp140.dll`, `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`) are not shipped. The NVIDIA CUDA runtime (`cudart_static.lib`) is statically linked under NVIDIA CUDA Toolkit EULA Attachment A. All three Windows variants ship pinned `pdfium.dll` next to `tona-parse.exe` and pinned `transcribe.dll` with CPU `ggml*.dll` next to `tona-server.exe` (all Authenticode-signed), and the Windows HIP build additionally ships upstream LLVM `libomp.dll` (Apache-2.0 with LLVM exception, Authenticode-signed) built with the static C runtime. Every shipped binary's runtime imports are checked during the release build (`scripts/release_imports.py`, `scripts/release_needed.py`).

## Build provenance

- Official release artifacts are built exclusively on GitHub-hosted runners from signed `v*` tags via [.github/workflows/release.yml](.github/workflows/release.yml).
- All GitHub Actions are pinned to full commit SHAs.
- GitHub immutable releases are enabled. Creating `v*` tags is restricted to repository administrators.
- The `build-macos`, `build-windows`, `build-windows-hip`, and `build-android` jobs run in the protected GitHub `release` environment with a `v*` deployment tag rule. `build-macos`, `build-windows`, and `build-windows-hip` fail closed if signing credentials are absent; `build-android` fails closed on partial keystore credentials and emits `tona-android-<version>-unsigned.apk` when no Android keystore is configured.
- Linux binaries are locally rebuilt and SHA-256 verified against the CI draft before signing (`scripts/release-verify-build.sh`).
- No developer-built local binaries are signed or published.

Release procedure and manual verification commands: [docs/maintain/release.md](docs/maintain/release.md).

## Team roles and review

- **Maintainer, approver, and committer:** Tobias Nawa (`@tobias-nawa`). Multi-factor authentication (MFA) is enforced on GitHub and all signing accounts.
- **Contributions:** All changes enter `main` through pull requests with required CI gates (`check-ok`, `tests-ok`, `pr-meta-ok`, `maintainer-verify`, and CodeQL).
- **Workflow approval and ownership:** Workflows from outside contributors require maintainer approval before running. Sensitive paths (`.github/CODEOWNERS`, workflows, updater, installer, and release scripts) remain maintainer-owned.

## Privacy policy

- **Zero telemetry:** Tona collects no telemetry, analytics, usage metrics, or crash reports. It never contacts external servers in the background.
- **100% local inference and data:** Prompts, chats, notes, and local search indexes stay on the user's machine. Both `tona-server` and `tona-app` listen on `127.0.0.1` loopback by default.
- **Optional network calls (user-controlled only):**
  1. **Model downloads:** Downloads from Hugging Face (`huggingface.co`, HTTPS, pinned commit and SHA-256) run only when explicitly requested by the user (`tona setup`, `tona models get`).
  2. **Update checks:** Daily checks against GitHub Releases fetch only `manifest.json` and `manifest.json.minisig` with no user identifier. Update checks are off by default and enabled only when the user opts in during setup or runs `tona update` ([docs/use/update.md](docs/use/update.md)).
  3. **Windows Visual C++ Redistributable:** When `vcomp140.dll` is missing on Windows, `tona.exe` offers to download the official Microsoft Visual C++ Redistributable only after user confirmation, and verifies Microsoft's Authenticode signature before running it.

Full user-facing privacy policy: [PRIVACY.md](PRIVACY.md).

## Compromise and revocation

If a signing key, certificate, or release credential is suspected of compromise:

1. Halt all signing and release publishing immediately.
2. Revoke affected credentials and GitHub Actions `release` environment secrets.
3. Request immediate certificate revocation from the issuing authority (Apple Developer or Microsoft Azure Artifact Signing).
4. Rotate the minisign release key using the offline backup key (`release/backup.pub`) as documented in [docs/maintain/release.md](docs/maintain/release.md#replace-the-main-key-lost-leaked-or-old).
5. Publish a GitHub Security Advisory detailing the affected versions, revoked certificates or keys, and user remediation steps.

Security reporting and threat model: [SECURITY.md](SECURITY.md).
