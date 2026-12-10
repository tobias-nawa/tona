# Google Play and F-Droid submission kit

Store listing text, Google Play Data Safety answers, and App Access review instructions for Tona on Android (`com.tobiasnawa.tona.mobile`).

Release procedure: [docs/maintain/mobile-stores.md](../../docs/maintain/mobile-stores.md). Fastlane and F-Droid localized files (`en-US` and `de-DE`) live in `mobile/android/fastlane/metadata/android/`.

## Store metadata (English, `en-US`)

| Field | Limit | Value |
|---|---|---|
| App name / Title | 30 chars | `tona - Local AI Companion` (25 chars; synced with `fastlane/metadata/android/en-US/title.txt`) |
| Category | - | Productivity |
| Free or paid | - | Free (no in-app purchases, no ads) |
| Website / Source | - | `https://github.com/tobias-nawa/tona` |
| Support URL | - | `https://github.com/tobias-nawa/tona/issues` |
| Privacy Policy URL | - | `https://github.com/tobias-nawa/tona/blob/main/PRIVACY.md` (optional GitHub Pages mirror: `https://tobias-nawa.github.io/tona/privacy.html` from [docs/privacy.html](../../docs/privacy.html)) |
| Developer contact email | - | Use the maintainer contact address published in [PRIVACY.md](../../PRIVACY.md) |

### Short description (77 / 80 chars)

Matches `mobile/android/fastlane/metadata/android/en-US/short_description.txt`:

```text
Local AI companion for chat, documents, notes, and todos on your own network.
```

### Full description (1,331 / 4,000 chars)

```text
tona is the open-source Android companion for your local tona server.

Run AI models on your own computer and reach your workspace from your phone or tablet over Wi-Fi or a private HTTPS tunnel. Everything stays on your own hardware without cloud accounts, subscriptions, or tracking.

Features
- Local AI chat: Stream answers from your local models with inline citations to your documents and notes.
- Canvas widgets: View charts and use an interactive calculator alongside your chat.
- Document capture and Android Share: Scan receipts and PDFs with CameraX, or share files from other apps directly into your local Documents archive.
- Voice dictation: Record 16 kHz WAV audio natively and transcribe it on your local server over LAN HTTP or HTTPS.
- Versioned Markdown notes: Read, edit, and browse previous versions of your notes.
- Todos with offline sync: Add, complete, and reorder tasks offline; queued edits sync once your server is reachable.
- Adaptive phone and tablet UI: Material 3 navigation bar on phones and split-pane layouts on tablets, in English and German.

Try it without a server
Tap "Try offline demo" on the first screen to test every feature with bundled sample data.

100% open source
Built with open-source libraries only: zero Google Play Services, zero Firebase, zero ML Kit, and zero analytics SDKs.
```

### German localization (`de-DE`)

German store metadata is tracked in `mobile/android/fastlane/metadata/android/de-DE/` (`title.txt`, `short_description.txt`, `full_description.txt`, `changelogs/1.txt`) alongside `en-US/` for both F-Droid and Google Play Console upload.

## Google Play Data Safety answers

Enter these answers in Google Play Console -> App content -> Data safety:

| Play Console question | Answer | Explanation |
|---|---|---|
| Does your app collect or share any of the required user data types? | No | The app never sends user data, device identifiers, diagnostics, or analytics to the developer or any third party. All network traffic goes strictly to the user's own self-hosted server. |
| Is all of the user data collected by your app encrypted in transit? | N/A (not shown when "No data collected" is selected) | HTTPS is enforced for all public hosts (`PrivateLanCleartextInterceptor`); cleartext HTTP is restricted to private RFC 1918 LAN and loopback hosts. |
| Independent security review | No | Open-source codebase with published security audits in `docs/security/audits/`. |
| Contains ads | No | No ad SDKs, no `AD_ID` permission. |
| Target audience | 18+ (not designed for children) | Productivity companion for self-hosted servers. |

### Third-party SDK audit

`mobile/android/app/build.gradle.kts` includes only open-source AndroidX, Compose, CameraX, ZXing, OkHttp, and Kotlinx libraries. It includes zero Google Play Services, zero Firebase, zero Crashlytics, zero ML Kit, and zero advertising or analytics SDKs.

## Google Play App Access / Review instructions

Select "All functionality in my app is available without any access restrictions" (or, if prompted to explain how reviewers reach screens behind pairing, select "All or some functionality is restricted" and provide the instructions below with no credentials required):

```text
tona is a companion client for a self-hosted local tona AI server on the user's own Wi-Fi network or private HTTPS endpoint. No account, username, or password is required to test the app.

How to test immediately without a server:
1. Open the app.
2. On the onboarding screen, tap "Try offline demo".
3. The app loads a complete offline workspace with sample chats, Canvas widgets, documents, todos, and versioned notes.

What reviewers can verify in offline demo mode:
- Chat: Open a conversation, tap source citations, send a message, open the Canvas sheet (charts and calculator), or test the voice dictation sheet.
- Todos: Create, complete, and edit tasks across Today, Upcoming, and Lists.
- Docs: Inspect sample documents, view extracted line items and summaries, open the pinch-zoom page viewer, or open the CameraX scanner.
- Notes: View, edit, and inspect version history of Markdown notes, and run unified search across chats, notes, and documents.
- Settings: Switch between English and German, change theme (System, Light, Dark), and test the optional Biometric unlock setting.

No user data is collected or sent to any developer or third-party server.
```
