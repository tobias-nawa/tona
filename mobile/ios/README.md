# Tona for iOS and iPadOS

Native SwiftUI companion app for iPhone and iPad (iOS 17+ / iPadOS 17+) that connects to a local `tona-app` server over LAN or HTTPS, with offline-first workspace caching and delta sync.

## Zero External Dependencies

This project uses only official Apple frameworks and the Swift standard library (`dependencies: []` in [Package.swift](Package.swift)):

- `SwiftUI`, `Foundation`, `URLSession` (REST, SSE streaming, hardened ephemeral no-redirect session)
- `Security` (Keychain storage for server URL and session cookie)
- `LocalAuthentication` (Face ID and Touch ID app lock, including cold-launch enforcement)
- `Network` (`NWBrowser` for `_tona._tcp.` Bonjour LAN discovery and `NWPathMonitor` reachability)
- `AVFoundation` (`AVCaptureSession` QR code scanner and `AVAudioRecorder` 16 kHz WAV dictation)
- `VisionKit` (`VNDocumentCameraViewController` auto-crop document scanner)
- `PDFKit` and `UIKit` (pinch-zoom document page viewer)
- `PhotosUI` and `UniformTypeIdentifiers` (photo attachments and OS Share Extension)

## Layout

| Path | Role |
|---|---|
| [Package.swift](Package.swift) | SwiftPM package for `TonaCore` (with `Bundle.module` `.lproj` resources) and `TonaCoreTests` |
| [project.yml](project.yml) | XcodeGen project spec for `TonaApp`, `TonaShareExtension`, and `TonaAppUITests` |
| `Sources/TonaCore/Sync/` | Base-62 `FractionalIndex`, RFC 9562 `UUIDv7`, `OfflineWorkspaceStore`, `SyncEngine`, `SyncMerge`, `MockSyncTransport` |
| `Sources/TonaCore/Localization/` | `L10n` runtime loader backed by `Resources/{en,de}.lproj/Localizable.strings` |
| `Sources/TonaApp/` | Adaptive iPhone 5-tab bar and iPadOS `NavigationSplitView`, offline status banners, Chat, Canvas, Todos (with offline reorder), Documents (with queued uploads), Notes (with conflict copy banners), and Settings |
| `Sources/TonaShareExtension/` | iOS Share Sheet extension uploading PDFs/images or queueing offline into `OfflineWorkspaceStore` |
| `Tests/TonaCoreTests/` | Unit tests for sync engine, fractional indexing, UUIDv7, EN/DE localization parity, security hardening, SSE, and pairing |
| `Tests/TonaAppUITests/` | Automated `XCUITest` suite covering Chat/Canvas, offline Todos sync/reorder, offline Notes, Documents transparency, and live EN/DE switching |

## Offline-First Sync

- `OfflineWorkspaceStore` persists todos (`sort_key`, `field_clocks`, `deleted_at`, `sync_rev`), cached notes, documents, chats, delta cursor, outbox operations, and queued uploads atomically under `Application Support/TonaOffline/` with `FileProtectionType.completeUntilFirstUserAuthentication` on iOS.
- `SyncEngine` monitors reachability via `NWPathMonitor` plus a manual offline toggle in Settings, pushes idempotent `UUIDv7` operations to `POST /api/sync/push`, flushes queued scans to `POST /api/documents`, and pulls deltas from `GET /api/sync?since=<cursor>`.
- Concurrent note edits surface a lossless `conflict_copy` banner so offline text is never dropped.
- Host-only AI actions (chat generation, voice transcription, OCR) disable cleanly with a plain notice when offline.

## Build and Test

Run the cross-platform SwiftPM test suite on macOS or Linux:

```sh
cd mobile/ios
swift test
```

Generate the Xcode project and run the automated `XCUITest` suite on iPhone or iPad Simulators (no live desktop host required; uses `--ui-testing` backed by `OfflineWorkspaceStore` and `MockSyncTransport`):

```sh
cd mobile/ios
xcodegen generate
xcodebuild test -project TonaMobile.xcodeproj -scheme TonaApp \
  -destination 'platform=iOS Simulator,name=iPhone 15 Pro' \
  CODE_SIGNING_ALLOWED=NO
```

## Pairing and Security

- Scan the QR code from `tona-app` (`http(s)://<host>:<port>/#token=<hex>`) or enter the host URL manually.
- Incoming `tona://` deep links are staged for explicit in-app confirmation (showing target host, scheme, and replacement warning) and deferred while locked.
- `TonaHTTPClient` uses an ephemeral `URLSession` with cookie storage disabled and blocks all HTTP redirects (`3xx`) so session cookies cannot leak cross-origin.
- Cold launch immediately engages the Face ID / Touch ID lock overlay whenever biometric lock is enabled on a paired session.
- Use `Settings -> Sign out & disconnect` to clear the local session (`DELETE /api/session`) or `Revoke all sessions` (`POST /api/sessions/revoke-all`).
