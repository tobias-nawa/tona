# Privacy policy

Tona runs locally on your machine. It collects no telemetry, analytics, usage statistics, or crash reports.

## What stays on your machine

- **Inference and prompts:** Models run on your own GPU and CPU. Prompts, responses, and prompt caches stay on your machine (`tona-server` listens on `127.0.0.1:8662` by default).
- **Chats, notes, and search index:** Everything in `tona-app` (chats, Markdown notes, and the local search index) is stored locally (`tona-app` listens on `127.0.0.1:8667` only).
- **No accounts or background tracking:** Tona requires no account, creates no user ID, and never contacts external servers in the background.

## Optional network requests

Tona makes network requests only when you trigger or enable them:

| Action | Host | What is sent | Control |
|---|---|---|---|
| Model downloads (`tona setup`, `tona models get`) | `huggingface.co` (HTTPS) | Standard HTTPS file download; files are checked against pinned commits and SHA-256 hashes (Hugging Face sees your IP) | Explicit user action only |
| Update checks (`tona update` or daily check) | `github.com` / GitHub Releases (HTTPS) | Downloads only `manifest.json` and `manifest.json.minisig` with no user identifier (GitHub sees your IP) | Off by default; opt-in during setup or via `tona update` ([docs/use/update.md](docs/use/update.md)) |
| Visual C++ Redistributable (Windows only, if `vcomp140.dll` is missing) | Microsoft download servers (HTTPS) | Standard HTTPS installer download; Microsoft Authenticode signature is verified before running | Only after user confirmation |

If you configure `tona-server` to listen beyond loopback (`0.0.0.0`) on your own network, traffic travels over plain HTTP unless you place an SSH tunnel or TLS reverse proxy in front of it ([SECURITY.md](SECURITY.md)).

## Mobile apps (iOS, iPadOS, and Android)

The official Tona companion apps collect no telemetry, analytics, crash reports, advertising identifiers, or usage statistics, include zero third-party tracking SDKs, and never contact developer-operated or third-party cloud servers.

- **Direct connection to your own server:** Chats, notes, documents, todos, and voice recordings are sent only to the self-hosted `tona-app` instance you pair over your local Wi-Fi network (LAN) or your own VPN/HTTPS endpoint. Public hosts require HTTPS.
- **On-device credentials and offline cache:** Session cookies and server URLs are stored locally in the iOS Keychain (`kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`) or Android Keystore (`EncryptedSharedPreferences`), with Android cloud Auto Backup disabled (`android:allowBackup="false"`).
- **Camera, microphone, biometrics, and local network:** Camera access (QR pairing and document scanning), microphone access (16 kHz WAV voice dictation), Face ID / Touch ID / BiometricPrompt lock, and local network / Bonjour / NSD discovery (`_tona._tcp`) stay strictly on-device and run only when you trigger them. Temporary voice recordings are deleted after upload or cancellation.
- **Offline demo mode:** Selecting "Try offline demo" loads bundled sample data locally on your device and makes zero network requests.
- **Deleting mobile data:** Use `Settings -> Sign out & disconnect` (or `Revoke all sessions`) inside the app to clear local credentials, or uninstall the app to remove all local caches.

## Removing local data

Run `tona uninstall` to remove Tona (you can choose whether to keep or delete downloaded models), or remove `~/.config/tona` and `~/.local/share/tona` directly.

## Contact

Privacy questions: [tobias@tobiasnawa.com](mailto:tobias@tobiasnawa.com).

Security and release signing: [SECURITY.md](SECURITY.md), [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md).
