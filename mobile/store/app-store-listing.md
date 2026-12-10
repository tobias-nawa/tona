# Apple App Store submission kit

Store listing text, Privacy Nutrition Label answers, Export Compliance declarations, and App Review notes for Tona on iOS and iPadOS (`com.tobiasnawa.tona.mobile`).

Release procedure: [docs/maintain/mobile-stores.md](../../docs/maintain/mobile-stores.md).

## Store metadata (English, `en-US`)

| Field | Limit | Value |
|---|---|---|
| Name | 30 chars | `tona - Local AI Companion` (25 chars) |
| Subtitle | 30 chars | `Private chat, notes & docs` (26 chars) |
| Primary Category | - | Productivity |
| Secondary Category | - | Utilities |
| Age Rating | - | 4+ (no objectionable content, no user-generated public feeds, no web browser) |
| Price | - | Free (no in-app purchases, no subscriptions) |
| Support URL | - | `https://github.com/tobias-nawa/tona/issues` |
| Marketing URL | - | `https://github.com/tobias-nawa/tona` |
| Privacy Policy URL | - | `https://github.com/tobias-nawa/tona/blob/main/PRIVACY.md` |

### Promotional text (152 / 170 chars)

```text
Connect your iPhone or iPad to your local tona server over Wi-Fi or HTTPS. Chat with your models, scan documents, dictate voice notes, and edit offline.
```

### Keywords (100 / 100 chars, deduplicated against Name and Subtitle)

```text
offline,self-hosted,llm,markdown,documents,pdf,scanner,todos,tasks,privacy,lan,voice,ocr,open source
```

### Description (1,371 / 4,000 chars)

```text
tona is the native iPhone and iPad companion for your local tona server.

Run AI models on your own desktop or workstation and access your workspace from your phone or tablet over Wi-Fi or a private HTTPS tunnel. Everything stays on your own hardware without cloud accounts, subscriptions, or tracking.

Features
- Local AI chat: Stream answers from your local models with inline citations to your own documents and notes.
- Canvas widgets: Inspect charts, key-point summaries, and an interactive calculator alongside your chat.
- Document scanner and Share Sheet: Scan paper receipts and PDFs with your camera, or share files from other apps directly into your local Documents archive.
- Voice dictation: Record 16 kHz WAV voice notes natively on iOS and transcribe them on your local server, even over plain LAN HTTP.
- Markdown notes with history: Read, edit, and scrub through previous note versions.
- Todos and offline queue: Add, check off, and reorder tasks offline; changes sync when your server is reachable.
- Adaptive layout: 5-tab navigation on iPhone and split-view workspace on iPad, in English and German.

Try it immediately
No server nearby? Tap "Try offline demo" on the first screen to explore every feature with bundled sample data.

Requirements
Requires a free, open-source self-hosted tona server on your network for live sync and model inference.
```

## Store metadata (German, `de-DE`)

| Field | Limit | Value |
|---|---|---|
| Name | 30 chars | `tona - Lokale KI` (16 chars) |
| Subtitle | 30 chars | `Privater Chat, Notizen & Doks` (29 chars) |
| Support URL | - | `https://github.com/tobias-nawa/tona/issues` |
| Marketing URL | - | `https://github.com/tobias-nawa/tona` |
| Privacy Policy URL | - | `https://github.com/tobias-nawa/tona/blob/main/PRIVACY.md` |

### Promotional text (`de-DE`, 154 / 170 chars)

```text
Verbinde iPhone oder iPad per WLAN oder HTTPS mit deinem lokalen tona-Server. Chatte mit lokalen Modellen, scanne Dokumente, diktiere und arbeite offline.
```

### Keywords (`de-DE`, 98 / 100 chars, deduplicated against Name and Subtitle)

```text
offline,self-hosted,llm,markdown,dokumente,pdf,scanner,aufgaben,todos,datenschutz,wlan,sprache,ocr
```

### Description (`de-DE`, 1,520 / 4,000 chars)

```text
tona ist der native iPhone- und iPad-Begleiter für deinen lokalen tona-Server.

Betreibe KI-Modelle auf deinem eigenen Desktop oder Rechner und greife per WLAN oder privatem HTTPS-Tunnel von iPhone und iPad auf deinen Arbeitsbereich zu. Alles bleibt auf deiner eigenen Hardware ohne Cloud-Konten, Abos oder Tracking.

Funktionen
- Lokaler KI-Chat: Streame Antworten deiner lokalen Modelle mit Quellenverweisen direkt in deine eigenen Dokumente und Notizen.
- Canvas-Widgets: Nutze Diagramme, strukturierte Zusammenfassungen und einen interaktiven Rechner direkt neben dem Chat.
- Dokumentenscanner und Share Sheet: Scanne Belege und PDFs mit der Kamera oder teile Dateien aus anderen Apps direkt in dein lokales Dokumentenarchiv.
- Sprachdiktat: Nimm 16-kHz-WAV-Sprachnotizen nativ auf iOS auf und transkribiere sie auf deinem lokalen Server, auch per LAN-HTTP.
- Markdown-Notizen mit Verlauf: Lies, bearbeite und vergleiche frühere Versionen deiner Notizen.
- Aufgaben und Offline-Warteschlange: Erstelle, hake ab und sortiere Aufgaben offline; Änderungen synchronisieren sich automatisch bei Verbindung.
- Anpassbares Layout: 5-Tab-Navigation auf dem iPhone und Split-View auf dem iPad, auf Deutsch und Englisch.

Sofort ausprobieren
Kein Server in Reichweite? Tippe auf dem Startbildschirm auf "Offline-Demo testen", um alle Funktionen mit Beispieldaten zu erkunden.

Voraussetzungen
Erfordert einen kostenlosen, quelloffenen tona-Server auf deinem eigenen Rechner für Live-Synchronisierung und lokale Modellinferenz.
```

## Apple Privacy Nutrition Label

Select "No, we do not collect data from this app" ("Data Not Collected") in `App Store Connect -> App Privacy`.

| Apple privacy category | Collected | Linked to user | Used for tracking | Reason |
|---|---|---|---|---|
| Contact Info | No | No | No | No account creation or email collection |
| Health & Fitness | No | No | No | Not accessed |
| Financial Info | No | No | No | Free open-source app with no payments |
| Location | No | No | No | No CoreLocation APIs or location permissions |
| Sensitive Info | No | No | No | Not collected |
| Contacts | No | No | No | Not accessed |
| User Content (Chats, Notes, Docs, Voice) | No | No | No | Sent only to the user's own self-hosted server; never transmitted to the developer or third parties |
| Browsing / Search History | No | No | No | Local workspace search only |
| Identifiers (User ID, Device ID) | No | No | No | No advertising ID, no device fingerprinting, no analytics ID |
| Purchases | No | No | No | No in-app purchases |
| Usage Data / Diagnostics | No | No | No | Zero telemetry, zero analytics, zero third-party crash SDKs |

Third-party SDKs linked in the iOS binary: none (`dependencies: []` in `mobile/ios/Package.swift`). Privacy manifests (`PrivacyInfo.xcprivacy`) are bundled in both `TonaApp` (declaring `NSPrivacyAccessedAPICategoryUserDefaults` reason `CA92.1`) and `TonaShareExtension`.

## Export Compliance

| Question in App Store Connect | Answer | Justification |
|---|---|---|
| Does your app use encryption? | Yes (exempt) / `ITSAppUsesNonExemptEncryption = false` | Uses only standard Apple OS frameworks (`URLSession` HTTPS/TLS and `Security.framework` Keychain) |
| Uses custom or non-standard encryption algorithms? | No | No custom cryptography is bundled |

## App Review Notes

Paste the text below into `App Review Information -> Notes` in App Store Connect (and into `Beta App Review Information` for External TestFlight). Set `Sign-in required` to No.

```text
tona is a free, open-source companion client for a self-hosted local tona AI server running on the user's own computer over LAN or HTTPS.

Guideline 3.1.3(f) (Free Stand-Alone Apps):
tona is 100% free and open-source software (MIT license) with no paid accounts, subscriptions, in-app purchases, or external purchase links. The onboarding link ("Need the desktop server?") opens setup documentation for the free open-source desktop server on GitHub.

How to test without a server (immediate offline demo):
1. Launch the app.
2. On the onboarding screen, tap "Try offline demo".
3. The app opens a complete local demo workspace with preloaded sample chats, Canvas widgets, documents, todos, and versioned Markdown notes. No account, login, or running server is needed.

Features you can test in offline demo mode:
- Chat tab: Open an existing conversation, tap inline document citations, or send a message to see streaming responses. Tap the Canvas button to inspect charts, key-point summaries, and evaluate expressions in the interactive calculator.
- Voice dictation: Tap the microphone button in the chat composer to test native audio recording and local demo transcription.
- Todos tab: Add tasks, check items off, open a task to edit subtasks, due dates, and lists, and switch between Today, Upcoming, and Lists.
- Docs tab: Browse sample documents, tap a document to inspect extracted line items and summaries, or use "Scan" to test the VisionKit document camera.
- Notes tab: Open a Markdown note, edit and save it, and open "Version history" to inspect earlier revisions. Use the top search bar to search across chats, notes, and documents.
- Settings tab: Switch language live between English and German, toggle light/dark appearance, view the Privacy Policy, or toggle Face ID / Touch ID / Passcode app lock (enabled when a device passcode is configured).

Permissions note:
- Local Network & Bonjour (_tona._tcp): Used strictly to discover the user's own tona server on their Wi-Fi network; onboarding displays live scanning status.
- Camera: Used only on user tap for pairing QR codes or scanning paper documents into the user's own server.
- Microphone: Used only on user tap for voice dictation sent to the user's own server.
- Face ID: Optional local app lock toggle in Settings (guarded against passcode-less devices).
- Share Extension: Shares up to 5 PDFs or images from Files or Photos into the paired local server (queues offline via the shared App Group container, or shows a prompt to pair first if no server is connected).

Privacy: Zero telemetry, zero third-party SDKs, and zero developer-operated servers.
```
