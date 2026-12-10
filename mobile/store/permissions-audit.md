# Mobile permissions audit

Complete audit of declared OS permissions, usage descriptions, entitlements, and security settings for Tona on iOS/iPadOS and Android. Every permission below is verified against live source code and required for a specific user-initiated feature.

## iOS and iPadOS (`mobile/ios/Sources/TonaApp/Info.plist`)

### Privacy usage descriptions and network declarations

| Key | Declared text / value | Code path | Trigger | Reviewer justification |
|---|---|---|---|---|
| `NSCameraUsageDescription` | `tona uses the camera to scan pairing QR codes and paper documents into your local server.` | QR pairing scanner (`AVCaptureSession`) and document scanner (`VNDocumentCameraViewController`) | User taps "Scan QR code" or "Scan" | Strictly on-demand for QR pairing and paper receipt/PDF capture; photos are never uploaded anywhere except the user's paired local server |
| `NSMicrophoneUsageDescription` | `tona records voice dictation and transcribes it on your local server.` | `AudioRecorderService.swift` (`AVAudioRecorder`, 16 kHz mono 16-bit PCM WAV) | User taps the microphone button in chat composer | Records audio only while the dictation sheet is open, deletes the temporary WAV file immediately on stop/cancel, and sends audio only to the user's paired server |
| `NSFaceIDUsageDescription` | `Unlock your local tona workspace with Face ID.` | `BiometricLockManager.swift` (`LAContext`) | User enables "Require Face ID" in Settings | Optional on-device biometric gate; authentication state stays strictly on-device |
| `NSLocalNetworkUsageDescription` | `tona discovers and connects to your local tona server on your Wi-Fi network.` | `BonjourBrowser.swift` (`NWBrowser`) and `TonaHTTPClient.swift` | Onboarding server discovery and LAN API requests | Required by iOS to browse `_tona._tcp` and connect to RFC 1918 LAN IP addresses hosting `tona-app` |
| `NSBonjourServices` | `["_tona._tcp"]` | `BonjourBrowser.swift` | Onboarding LAN discovery | Scoped exclusively to Tona's own mDNS service type (`_tona._tcp`) |

### Transport, encryption, and extension settings

| Key / File | Value | Purpose |
|---|---|---|
| `NSAppTransportSecurity` -> `NSAllowsLocalNetworking` (`TonaApp` and `TonaShareExtension`) | `true` | Allows HTTP connections only to local LAN hosts (`.local` and RFC 1918 addresses); public internet hosts still require ATS HTTPS |
| `ITSAppUsesNonExemptEncryption` (Export Compliance) | `false` (configured for release) | App uses only Apple OS HTTPS/TLS and Keychain encryption; no custom cryptography |
| `CFBundleURLTypes` (`TonaApp`) | Scheme `tona` | Handles pairing deep links to the user's local server |
| `NSExtensionActivationRule` (`TonaShareExtension/Info.plist`) | Max 5 files, max 5 images (`com.apple.share-services`) | Accepts shared PDFs and images from Files/Photos to upload to the user's paired server (`POST /api/documents`) |
| `TonaApp.entitlements` & `TonaShareExtension.entitlements` | App Group + Keychain access group | Shares the paired server URL and Keychain session (`kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`) between the main app and Share Extension |

## Android (`mobile/android/app/src/main/AndroidManifest.xml`)

### Declared permissions

| Permission | Protection level | Code path | Trigger | Reviewer justification |
|---|---|---|---|---|
| `android.permission.INTERNET` | Normal | `TonaClient.kt` (OkHttp REST + SSE) and `NsdDiscovery.kt` (`NsdManager`) | Pairing, syncing, chat streaming, and `_tona._tcp.` LAN discovery | Connects only to the user-configured `tona-app` server on LAN or private HTTPS |
| `android.permission.ACCESS_NETWORK_STATE` | Normal | Connectivity check for offline queue and sync state | Detecting online/offline transitions | Queues offline writes safely and flushes `/api/sync/push` when connectivity returns |
| `android.permission.CAMERA` | Dangerous (runtime prompt) | `QrScannerScreen.kt` and `DocumentScannerScreen.kt` (CameraX + ZXing) | User taps "Scan QR code" or "Scan" | Used only while the scanner screen is active; camera frames are processed on-device and scanned pages upload only to the user's paired server |
| `android.permission.RECORD_AUDIO` | Dangerous (runtime prompt) | `VoiceRecorder.kt` (`AudioRecord`, 16 kHz mono 16-bit PCM WAV) | User taps the microphone button in chat composer | Active only while the dictation sheet is open; buffered in memory, cleared on cancel, and sent only to the user's paired server |
| `android.permission.USE_BIOMETRIC` | Normal | `BiometricPrompt` lock gate | User enables "Biometric unlock" in Settings | Optional local device authentication; biometric data never leaves the OS |

### Hardware features, backup, and network security

| Declaration | Value | Security purpose |
|---|---|---|
| `android.hardware.camera` | `android:required="false"` | Tablets and devices without cameras can still install the app and pair via manual URL or LAN discovery |
| `android.hardware.microphone` | `android:required="false"` | Devices without microphones can still install and use all non-voice features |
| `android:allowBackup` | `false` | Prevents Android Auto Backup from copying local workspace cache or session metadata to cloud backup storage |
| `android:networkSecurityConfig` | `@xml/network_security_config` | Permits LAN IPv4/local-domain cleartext at the platform layer while `TonaClient` (`PrivateLanCleartextInterceptor` and `PairingUrl`) strictly rejects cleartext HTTP to any non-private public host before a socket opens |
| `ShareReceiverActivity` | `ACTION_SEND` (`application/pdf`, `image/*`, `text/plain`) and `ACTION_SEND_MULTIPLE` (`application/pdf`, `image/*`) | Files shared documents directly into the user's local server archive |
| `SessionStore.kt` | `AndroidKeyStore` (`AES/GCM/NoPadding`, 256-bit key, random 96-bit IV) | Encrypts stored server URL, device token, and session cookie at rest |

## Absent high-risk permissions verification

Verified absent from both `mobile/ios/Sources/TonaApp/Info.plist` and `mobile/android/app/src/main/AndroidManifest.xml`:

- Location (`NSLocationWhenInUseUsageDescription`, `NSLocationAlways*`, `ACCESS_FINE_LOCATION`, `ACCESS_COARSE_LOCATION`, `ACCESS_BACKGROUND_LOCATION`): none
- Tracking and advertising (`NSUserTrackingUsageDescription`, `com.google.android.gms.permission.AD_ID`): none
- Contacts, Calendar, Call Logs, SMS, Phone State (`NSContactsUsageDescription`, `READ_CONTACTS`, `READ_CALL_LOG`, `READ_SMS`, `READ_PHONE_STATE`): none
- Broad storage / photo library access (`NSPhotoLibraryUsageDescription`, `READ_EXTERNAL_STORAGE`, `WRITE_EXTERNAL_STORAGE`, `MANAGE_EXTERNAL_STORAGE`, `READ_MEDIA_*`): none (iOS uses system picker / Share Sheet; Android uses system intent / CameraX)
- Background execution modes (`UIBackgroundModes`, `FOREGROUND_SERVICE*`, `RECEIVE_BOOT_COMPLETED`): none
- Bluetooth and Nearby Wi-Fi (`NSBluetoothAlwaysUsageDescription`, `BLUETOOTH_*`, `NEARBY_WIFI_DEVICES`): none
- Package visibility / installed apps (`QUERY_ALL_PACKAGES`): none
