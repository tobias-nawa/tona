# Mobile store releases (maintainers)

Release runbook for shipping Tona's iOS/iPadOS and Android companion apps to Apple TestFlight, the Apple App Store, Google Play, F-Droid, and GitHub Releases.

Store copy, privacy answers, review notes, and permission audits live in [mobile/store/](../../mobile/store/app-store-listing.md).

## Release targets at a glance

| Store | Platform | Artifact | Signing | Listing source |
|---|---|---|---|---|
| Apple TestFlight and App Store | iOS 17+ / iPadOS 17+ | `.xcarchive` uploaded via `xcodebuild -exportArchive` | Apple Distribution + automatic provisioning (`DEVELOPMENT_TEAM`) | [app-store-listing.md](../../mobile/store/app-store-listing.md) |
| Google Play | Android 8.0+ (`minSdk 26`, `targetSdk 35`) | Signed Android App Bundle (`.aab`) | Play App Signing + local upload keystore | [play-store-listing.md](../../mobile/store/play-store-listing.md) |
| F-Droid | Android 8.0+ | Reproducible unsigned/rebuilt APK from git tag | F-Droid build server (or maintainer reproducible check) | `mobile/android/fastlane/metadata/android/{en-US,de-DE}/` |
| GitHub Releases (sideload) | Android 8.0+ | Signed release APK + `SHA256SUMS` | Maintainer release keystore + offline minisign manifest | [release.md](release.md) |

## Pre-release checklist

1. Verify unit and UI tests pass on a clean checkout:
   ```sh
   just test-mobile-ios
   just test-mobile-android
   ```
2. Bump versions consistently across both mobile projects before tagging:
   - iOS: `MARKETING_VERSION` and `CURRENT_PROJECT_VERSION` in `mobile/ios/project.yml` (and matching `CFBundleShortVersionString` / `CFBundleVersion` in `Info.plist`).
   - Android: `versionName` and strictly increasing integer `versionCode` in `mobile/android/app/build.gradle.kts`.
3. Confirm [PRIVACY.md](../../PRIVACY.md) and [permissions-audit.md](../../mobile/store/permissions-audit.md) match the current `Info.plist` usage descriptions and `AndroidManifest.xml` permissions.
4. Confirm offline demo mode (`Try offline demo`) works end-to-end without a running server, because both Apple and Google reviewers test through that path.

## Apple App Store and TestFlight

### 1. Apple Developer Portal identifiers (one-time setup)

Register these identifiers in the Apple Developer Portal under your team account:

| Identifier type | Value | Purpose |
|---|---|---|
| App Group | `group.com.tobiasnawa.tona.mobile` | Shared container between `TonaApp` and `TonaShareExtension` |
| App ID (main app) | `com.tobiasnawa.tona.mobile` | Main iOS/iPadOS application; enable the App Groups capability and attach `group.com.tobiasnawa.tona.mobile` |
| App ID (Share Extension) | `com.tobiasnawa.tona.mobile.share` | iOS Share Sheet target; enable the App Groups capability and attach `group.com.tobiasnawa.tona.mobile` |

Confirm `mobile/ios/project.yml` and both `.entitlements` files match `com.tobiasnawa.tona.mobile`, `com.tobiasnawa.tona.mobile.share`, and `group.com.tobiasnawa.tona.mobile` before archiving.

### 2. App Store Connect record (one-time setup)

1. In App Store Connect, create a new iOS app bound to Bundle ID `com.tobiasnawa.tona.mobile`, SKU `tona-mobile`, primary language English (U.S.), and add German (`de-DE`) as a secondary localization.
2. Fill App Information, App Privacy ("Data Not Collected"), Pricing ("Free"), and App Review Notes from [mobile/store/app-store-listing.md](../../mobile/store/app-store-listing.md).
3. Set the Privacy Policy URL to `https://github.com/tobias-nawa/tona/blob/main/PRIVACY.md`.
4. Generate an App Store Connect API key (`.p8`) with the App Manager role for headless CLI uploads. Keep the `.p8` file outside the repository with `chmod 600`.

### 3. Export Compliance

Tona uses only standard Apple operating system encryption (HTTPS/TLS via `URLSession` and Keychain storage via `Security.framework`). It ships no custom or proprietary cryptography.

- Set `ITSAppUsesNonExemptEncryption` to `false` in `mobile/ios/Sources/TonaApp/Info.plist` (and in App Store Connect Export Compliance if prompted on first upload).
- No annual BIS self-classification report is required for standard HTTPS/TLS and OS Keychain usage.

### 4. Archive and upload from macOS CLI

Requires macOS with Xcode 15.4+ and XcodeGen (`brew install xcodegen`). Never commit a Team ID, `.p8` key, or signing certificate into the repository.

```sh
# Dry-run archive only (no upload to App Store Connect)
DEVELOPMENT_TEAM=<TEAM_ID> scripts/ios-testflight.sh --archive-only

# Archive and upload to TestFlight using an App Store Connect API key
DEVELOPMENT_TEAM=<TEAM_ID> \
ASC_KEY_PATH=~/secure/AuthKey_KEYID.p8 \
ASC_KEY_ID=<KEY_ID> \
ASC_ISSUER_ID=<ISSUER_UUID> \
scripts/ios-testflight.sh
```

`scripts/ios-testflight.sh` runs `xcodegen generate`, builds a Release `.xcarchive` for `generic/platform=iOS`, renders a temporary copy of [mobile/ios/ExportOptions-AppStore.plist](../../mobile/ios/ExportOptions-AppStore.plist) with your `DEVELOPMENT_TEAM` under `work/tmp/`, and runs `xcodebuild -exportArchive` to upload directly to App Store Connect.

### 5. Internal TestFlight vs. External Beta vs. App Store

| Track | Apple review required | Testers | Notes |
|---|---|---|---|
| Internal TestFlight | No | Up to 100 App Store Connect team members | Available minutes after processing finishes; use for smoke testing on physical iPhones and iPads |
| External TestFlight | Beta App Review (first build of each `MARKETING_VERSION`) | Up to 10,000 external testers or public invite link | Paste the "Try offline demo" instructions from [app-store-listing.md](../../mobile/store/app-store-listing.md) into Beta App Review Information |
| App Store Production | Full App Review | Public | Attach screenshots for 6.9-inch iPhone and 13-inch iPad, verify Export Compliance (`false`), and submit |

## Google Play Store

### 1. Upload keystore generation and backup (one-time setup)

Generate a dedicated PKCS12 upload keystore offline and store it outside the repository (with an encrypted offline backup alongside your hardware signing backup keys):

```sh
keytool -genkeypair -v \
  -keystore ~/secure/tona-android-upload.p12 \
  -storetype PKCS12 \
  -alias tona-upload \
  -keyalg RSA \
  -keysize 4096 \
  -validity 10000
```

Never commit `.p12`, `.jks`, or keystore passwords to git. Export the public certificate (`keytool -export -rfc ...`) if Play Console requests an upload key registration.

### 2. Play Console setup (one-time setup)

1. Create the app in Google Play Console with package name `com.tobiasnawa.tona.mobile`, default language English (United States), free distribution, no ads.
2. Enable Play App Signing so Google manages the distribution key while you retain the upload key.
3. Fill Store Listing (`en-US` and `de-DE`), Privacy Policy URL (`https://github.com/tobias-nawa/tona/blob/main/PRIVACY.md`), App Access ("Try offline demo"), and Data Safety ("No data collected, no data shared") from [mobile/store/play-store-listing.md](../../mobile/store/play-store-listing.md).
4. Complete the Content Rating (IARC), Target Audience (18+ or 13+, not designed for children), News/Health/Financial declarations ("No"), and Government Apps ("No").

### 3. Build the signed Android App Bundle (`.aab`)

```sh
cd mobile/android
TONA_ANDROID_KEYSTORE_PATH=~/secure/tona-android-upload.p12 \
TONA_ANDROID_KEYSTORE_PASSWORD=... \
TONA_ANDROID_KEY_ALIAS=tona-upload \
TONA_ANDROID_KEY_PASSWORD=... \
./gradlew clean testDebugUnitTest bundleRelease --no-daemon
```

The signed bundle is written to `mobile/android/app/build/outputs/bundle/release/app-release.aab` (when the four `TONA_ANDROID_KEYSTORE_*` / `TONA_ANDROID_KEY_*` environment variables are unset, Gradle produces an unsigned bundle and never falls back to the debug keystore). Verify the signature:

```sh
jarsigner -verify -verbose -certs app/build/outputs/bundle/release/app-release.aab
```

### 4. Track progression

1. **Internal testing:** Upload `.aab` to the Internal testing track first (available immediately, no Play review) and install on physical phone and tablet test devices.
2. **Closed testing:** Promote the verified build to Closed testing (required for new personal Play Console accounts before production access).
3. **Open testing / Production:** Promote the exact tested `.aab` (do not rebuild with a different binary) once crash/ANR metrics are clean and review notes are in place.

## F-Droid and GitHub Releases sideloading

Tona for Android uses only open-source libraries (no Google Play Services, Firebase, ML Kit, or telemetry SDKs).

### Reproducible APK build configuration

`mobile/android/app/build.gradle.kts` disables the encrypted Google Play dependency block:

```kotlin
dependenciesInfo {
    includeInApk = false
    includeInBundle = false
}
```

This keeps release APKs reproducible and passes F-Droid's scanner (`fdroid scanner` flags APKs containing Google's encrypted `SigningBlock` dependency metadata).

### Fastlane metadata layout

F-Droid reads store metadata directly from `mobile/android/fastlane/metadata/android/`:

```text
mobile/android/fastlane/metadata/android/
  en-US/
    title.txt
    short_description.txt
    full_description.txt
    changelogs/<versionCode>.txt   # add per tagged release
  de-DE/
    title.txt
    short_description.txt
    full_description.txt
    changelogs/<versionCode>.txt   # add per tagged release
```

Add `changelogs/<versionCode>.txt` (under 500 characters per locale) whenever `versionCode` is incremented for a release.

### Building a sideload APK for GitHub Releases

Tagged releases build the Android APK automatically in `.github/workflows/release.yml` (`build-android`) using the optional `ANDROID_KEYSTORE_B64`, `ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS`, and `ANDROID_KEY_PASSWORD` secrets in the protected `release` environment, shipping `tona-android-<version>.apk` (or `tona-android-<version>-unsigned.apk` when unset) with `SHA256SUMS`, the SPDX 2.3 SBOM, and GitHub build attestations.

For a local release APK build:

```sh
cd mobile/android
TONA_ANDROID_KEYSTORE_PATH=~/secure/tona-android-release.p12 \
TONA_ANDROID_KEYSTORE_PASSWORD=... \
TONA_ANDROID_KEY_ALIAS=tona-release \
TONA_ANDROID_KEY_PASSWORD=... \
./gradlew clean testDebugUnitTest assembleRelease --no-daemon
```

1. With the four environment variables set, Gradle signs `app/build/outputs/apk/release/app-release.apk` using APK Signature Scheme v2/v3; verify with `apksigner verify --print-certs`. Without them, Gradle writes `app/build/outputs/apk/release/app-release-unsigned.apk` (`signingConfig = null`).
2. Verify the APK is free of non-free dependency blocks (`unzip -l` and `apksigner verify`).
3. Tagged release assets include `tona-android-<version>.apk` in `SHA256SUMS`, `tona-sbom.spdx.json`, and GitHub build attestations per [docs/maintain/release.md](release.md).
