# Tona for Android

Native Android phone and tablet companion for `tona-app`, written in Kotlin and Jetpack Compose with Material 3 Adaptive layouts (`minSdk 26`, `targetSdk 35`).

## Features

- **Adaptive phone and tablet layout:** 5-tab Material 3 navigation bar, chats drawer, and Canvas modal bottom sheet on phones (such as Samsung Galaxy A16); `NavigationRail` and two-pane Chat+Canvas / List+Detail layouts on tablets (such as Samsung Galaxy Tab A9+).
- **Local network pairing:** CameraX + ZXing QR scanner (`http(s)://<host>:<port>/#token=<hex>`), Android `NsdManager` `_tona._tcp.` discovery, manual URL entry, and an offline demo mode.
- **Security:** Session cookies stored in Android Keystore (`EncryptedSharedPreferences`), optional `BiometricPrompt` lock, cleartext HTTP restricted to private LAN addresses while public hosts require HTTPS, and single-device or all-device sign-out (`POST /api/sessions/revoke-all`).
- **Chat, Canvas, Voice, Documents, Todos, and Notes:** Live SSE streaming chat with inline citations, interactive Canvas charts and calculator with history, native `AudioRecord` WAV dictation over LAN HTTP, CameraX document capture, Android Share Intent (`ACTION_SEND` / `ACTION_SEND_MULTIPLE`) filing into Documents, pinch-zoom document viewer, and version-history scrubbing for Notes.
- **100% FOSS and F-Droid ready:** Zero Google Play Services, Firebase, or ML Kit dependencies. Reproducible F-Droid build settings (`dependenciesInfo` disabled) and `fastlane/metadata/android/` listings in English and German.

## Build and install

### Prerequisites

- Android Studio (Ladybug or newer) or Android SDK command-line tools with Platform 35 and JDK 17+.
- USB debugging enabled on your phone or tablet (`adb devices`).

### Command line

```sh
cd mobile/android
./gradlew testDebugUnitTest
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

### Android Studio

1. Open `mobile/android` directly in Android Studio.
2. Select a connected Samsung Galaxy A16, Galaxy Tab A9+, or Android emulator.
3. Click **Run** (`app`).

## Localization

Default language is English (`app/src/main/res/values/strings.xml`), with full German localization (`app/src/main/res/values-de/strings.xml`) switchable live in Onboarding and Settings.
