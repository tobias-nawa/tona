# AGENTS.md: mobile (iOS and Android)

Read the root [AGENTS.md](../AGENTS.md), [mobile/README.md](README.md), [docs/architecture/app-api.md](../docs/architecture/app-api.md), and [docs/architecture/data-model.md](../docs/architecture/data-model.md) first.

## Build and test

```sh
just test-mobile-ios                                        # SwiftPM tests (TonaCoreTests on macOS or Linux)
just test-mobile-android                                    # Kotlin unit + Compose/Robolectric UI tests
cd mobile/ios && xcodegen generate                          # regenerate Xcode project (macOS)
cd mobile/android && ./gradlew assembleDebug                # build debug APK
```

On macOS with Xcode installed, run `TonaAppUITests` with `xcodebuild test -project mobile/ios/TonaMobile.xcodeproj -scheme TonaApp` against an iOS Simulator.

## Modules

- **iOS (`mobile/ios/`):** keep networking, models, sync, fractional indexing, localization, and storage logic inside `Sources/TonaCore/` so it stays testable with `swift test` on Linux and macOS. In `Sources/TonaApp/`, `AppState` composes focused coordinators (`AuthCoordinator`, `SyncCoordinator`, `NavigationRouter`, `AppBootstrap`) alongside `ChatViewModel` and `WorkspaceViewModel`. Keep Share Sheet upload logic in `Sources/TonaShareExtension/`.
- **Android (`mobile/android/`):** keep HTTP/SSE clients and encrypted storage in `data/`, offline outbox and delta sync logic in `sync/`, and Jetpack Compose screens in `ui/`. `TonaAppViewModel` composes `SessionHost` (using `SupervisorJob(scope.coroutineContext[Job])` for structured concurrency), `AuthCoordinator`, `SyncCoordinator`, `NavigationCoordinator`, and `WorkspaceCoordinator`. Cover new screens and offline flows with JUnit and Compose/Robolectric UI tests under `app/src/test/`.

## Offline outbox and fractional indexing

- Shared JSON schemas and golden vectors live in `data/contracts/` and are verified on both platforms by `ContractVectorTests.swift` (iOS) and `ContractVectorTest.kt` (Android).
- Sync uses the canonical v1 wire contract (`protocol_version: 1`, typed todo items, no legacy alias decoders). `POST /api/pair/exchange` and `POST /api/auth` return `api_version`, `min_client_api`, and `capabilities` so clients verify compatibility before syncing.
- Every offline write enqueues an outbox operation with a unique client-generated `op_id`, an RFC3339Nano/HLC `client_ts`, and `base_rev`, then pushes batches to `POST /api/sync/push` and reconciles deltas from `GET /api/sync?since=<cursor>`.
- Keep `op_id` stable across retries so the server's `sync.db` idempotency table deduplicates retried pushes.
- Reorder todos with base-62 fractional `sort_key` strings computed between adjacent items; never rewrite every row in a list.
- Merge concurrent todo edits per field using `field_clocks_json` and honor `deleted_at` tombstones so deleted items stay deleted across offline devices.
- Never silently overwrite a diverged note; surface `conflict_copy` paths returned by `/api/sync/push`.

## Localization parity (EN and DE)

- Add every user-visible string to both English and German in the same commit (`tools/gates/mobile_i18n.py` enforces key, value, and format-placeholder parity across iOS `.strings` and Android `strings.xml`):
  - iOS: `Sources/TonaCore/Resources/{en,de}.lproj/Localizable.strings` and `Sources/TonaApp/Resources/{en,de}.lproj/Localizable.strings` (keep both bundles in sync; `Sources/TonaCore/Localization/TonaStrings.swift` forwards to `L10n`, verified by `mobile_i18n.py`, `TonaStringsTests`, and `LocalizationParityTests`).
  - Android: `app/src/main/res/values/strings.xml` and `app/src/main/res/values-de/strings.xml` (plus `fastlane/metadata/android/` when store listings change).
- Update `tools/gates/english.py` allow lists only for German resource directories, never for Kotlin or Swift source files outside localization catalogs.

## Dependencies and security

- **Zero-bloated-dependency policy:** iOS uses Apple system frameworks only (`dependencies: []` in `Package.swift`). Android stays 100% FOSS and F-Droid compatible with zero Google Play Services, Firebase, ML Kit, or telemetry SDKs. Any new Android library requires an accepted issue, a pinned version in `gradle/libs.versions.toml`, and an entry in [docs/contribute/licenses.md](../docs/contribute/licenses.md).
- **Session and transport security:** send `X-Tona-App: 1` and matching `Origin` on every `/api/` request; store session cookies only in iOS Keychain (`kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`) or Android Keystore (`EncryptedSharedPreferences`). Allow cleartext HTTP only for private LAN and loopback hosts; require HTTPS for public hosts.
