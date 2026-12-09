# Tona for iOS and iPadOS

Native SwiftUI companion app for iPhone and iPad (iOS 17+ / iPadOS 17+) that connects to a local `tona-app` server over LAN or HTTPS.

## Zero External Dependencies

This project uses only official Apple frameworks and the Swift standard library (`dependencies: []` in [Package.swift](Package.swift)):

- `SwiftUI`, `Foundation`, `URLSession` (REST and SSE streaming)
- `Security` (Keychain storage for server URL and session cookie)
- `LocalAuthentication` (Face ID and Touch ID app lock)
- `Network` (`NWBrowser` for `_tona._tcp.` Bonjour LAN discovery)
- `AVFoundation` (`AVCaptureSession` QR code scanner and `AVAudioRecorder` 16 kHz WAV dictation)
- `VisionKit` (`VNDocumentCameraViewController` auto-crop document scanner)
- `PDFKit` and `UIKit` (pinch-zoom document page viewer)
- `PhotosUI` and `UniformTypeIdentifiers` (photo attachments and OS Share Extension)

## Layout

| Path | Role |
|---|---|
| [Package.swift](Package.swift) | SwiftPM package for `TonaCore` and `TonaCoreTests` (builds on macOS and Linux) |
| [project.yml](project.yml) | XcodeGen project spec for `TonaApp` and `TonaShareExtension` |
| `Sources/TonaCore/` | Cross-platform models, pairing URL parser, SSE parser, HTTP client, Keychain store, formula evaluator, offline demo backend, and EN/DE strings |
| `Sources/TonaApp/` | Adaptive iPhone 5-tab bar and iPadOS `NavigationSplitView`, Onboarding, Chat, Canvas sheet, Todos, Documents, Notes, Unified Search, and Settings |
| `Sources/TonaShareExtension/` | iOS Share Sheet extension uploading PDFs and images directly to `POST /api/documents` |
| `Tests/TonaCoreTests/` | Unit tests for pairing, SSE streaming, calculator evaluation, HTTP headers, offline demo, and localization |

## Build and Test

Run the cross-platform SwiftPM test suite on macOS or Linux:

```sh
cd mobile/ios
swift test
```

Generate and open the iOS/iPadOS Xcode project on macOS (requires Xcode 15.4+ and XcodeGen):

```sh
cd mobile/ios
xcodegen generate
open TonaMobile.xcodeproj
```

Or build for the iOS Simulator from the command line:

```sh
xcodebuild -project TonaMobile.xcodeproj -scheme TonaApp \
  -destination 'platform=iOS Simulator,name=iPhone 15 Pro' \
  CODE_SIGNING_ALLOWED=NO build
```

## Pairing and Security

- Scan the QR code from `tona-app` (`http(s)://<host>:<port>/#token=<hex>`) or enter the server URL manually.
- The client exchanges the token via `POST /api/session` with `X-Tona-App: 1` and matching `Origin` headers, then stores the session cookie in the iOS Keychain (`kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`).
- Use `Settings -> Sign out & disconnect` to clear the local session (`DELETE /api/session`) or `Revoke all sessions` (`POST /api/sessions/revoke-all`).
- Select `Try offline demo` during onboarding to explore all screens with local sample data without a running server.
