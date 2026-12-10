# Tona mobile apps

Native iOS/iPadOS and Android companion apps that connect to a local `tona-app` server over LAN or HTTPS and support offline reads and queued edits.

## Apps and layout

| Path | Platform | Targets and modules |
|---|---|---|
| [ios/](ios/README.md) | iOS 17+ / iPadOS 17+ (SwiftUI) | `TonaCore` (SwiftPM library), `TonaApp` (adaptive iPhone 5-tab and iPad split view), `TonaShareExtension` (Share Sheet upload to `POST /api/documents`), `TonaCoreTests` (SwiftPM unit tests), `TonaAppUITests` (XCUITest on macOS Simulator) |
| [android/](android/README.md) | Android 8.0+ (`minSdk 26`, `targetSdk 36`, Kotlin + Jetpack Compose) | `data` (REST/SSE client, Keystore session store, local cache), `sync` (offline outbox, fractional indexing, delta pull/push), `ui` (Material 3 adaptive phone/tablet screens, QR scanner, document capture), JUnit + Compose/Robolectric UI tests |

## Build and test

```sh
just test-mobile-ios            # runs `swift test` in mobile/ios (macOS or Linux)
just test-mobile-android        # runs `./gradlew testDebugUnitTest` in mobile/android
```

Platform guides for Simulator, XcodeGen, Android Studio, and APK installs: [mobile/ios/README.md](ios/README.md) and [mobile/android/README.md](android/README.md). Store release runbook (TestFlight, App Store, Google Play, F-Droid): [docs/maintain/mobile-stores.md](../docs/maintain/mobile-stores.md) and [mobile/store/](store/app-store-listing.md).

## Shared client architecture

Both mobile apps share the same server contract and offline sync design with `app/web/`:

- **API contract:** pairing QR (`/#token=<hex>`), `POST /api/session` with `X-Tona-App: 1` and matching `Origin`, REST and SSE streaming, and `/api/sync` + `/api/sync/push` ([docs/architecture/app-api.md](../docs/architecture/app-api.md)).
- **Data and offline sync:** client-queued outbox operations with idempotency keys (`op_id`), base-62 fractional `sort_key` ordering for todos, per-field LWW clocks (`field_clocks_json`), soft-delete tombstones (`deleted_at`), and non-destructive note conflict copies ([docs/architecture/data-model.md](../docs/architecture/data-model.md)).
- **Localization:** English and German parity across both apps, switchable live in Onboarding and Settings.
- **Dependencies:** zero third-party packages on iOS (`dependencies: []` in `Package.swift`); 100% FOSS and F-Droid ready on Android (zero Google Play Services, Firebase, or ML Kit).

Contributor rules and invariants: [mobile/AGENTS.md](AGENTS.md).
