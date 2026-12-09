# Localization guide

`tona-app` stores UI translations in OASIS XLIFF 2.0 files under `app/locales/`. English (`app/locales/en.xlf`) is the source catalog and automatic fallback for any missing key.

## Quick start: add a new language

1. Copy `app/locales/en.xlf` to `app/locales/<bcp47>.xlf` (for example `app/locales/fr.xlf` or `app/locales/pt-br.xlf`).
2. Add `trgLang="<bcp47>"` to the `<xliff>` root element and set the `<file>` `<notes>` entries `locale-name` (English name) and `locale-native-name` (name in that language).
3. Add a `<target>` element inside every `<segment>`, keeping the exact `<source>` text and every `{placeholder}` unchanged.
4. Run the catalog validation tests and browser checks:

```sh
GOMAXPROCS=2 scripts/go.sh -C app test -race -count=1 ./internal/i18n/... ./web/... ./internal/server/...
just test-ui
```

No Go code changes are required to register a new language. `app/locales/embed.go` embeds every `*.xlf` file at build time, and `GET /api/i18n` lists every loaded catalog automatically.

## Core rule: translate for native users, never word-for-word

Do not translate English UI strings literally. Ask what a native speaker expects to see in a modern desktop or mobile app on macOS, iOS, Windows, or Linux.

- Match the user's mental model, not English word order.
- Prefer short, conventional action verbs over literal calques (`Settings` -> `Einstellungen`, `Version history` -> `Versionsverlauf`, `Restore this version` -> `Diese Version wiederherstellen`, `Reorganize` -> `Neu ordnen`, `Knowledge` -> `Wissen`, `Scheduled` -> `Geplant`, `New chat` -> `Neuer Chat`, `Search` -> `Suchen`, `Appearance` -> `Erscheinungsbild`).
- Keep button labels scannable and direct (1 to 3 words whenever possible).

## Reference platform glossaries

Check established platform terminology before inventing a label:

| Source | Best for |
|---|---|
| Apple Human Interface Guidelines & macOS/iOS localization | Settings, Appearance (`System`, `Hell`, `Dunkel`), sidebar labels, dialogs |
| Microsoft Localization Style Guide | Desktop controls, menus, error messages, keyboard shortcuts |
| GNOME & KDE translation teams | Linux desktop terms, file dialogs, technical controls |
| Unicode CLDR | Date, time, plural, and locale naming conventions |

## Brand and technical glossary

Keep brand names and established technical terms untranslated when native speakers use the English term in daily software:

| Category | Keep untranslated | Translate naturally |
|---|---|---|
| Product and features | `tona`, `tona-app`, `Canvas`, `Lookback` | `Notes`, `Documents`, `Sources`, `Scheduled`, `Knowledge`, `Settings` |
| File formats and protocols | `Markdown`, `PDF`, `JSON`, `QR`, `LAN`, `HTTP`, `HTTPS`, `.ics`, `.md` | `Upload`, `Export`, `File`, `Folder`, `Original` |
| Hardware and fonts | `GPU`, `OCR`, `IBM Plex Sans`, `JetBrains Mono`, `OFL` | `Theme`, `Appearance`, `Typography`, `Language` |
| CLI commands and flags | `tona start`, `tona update`, `tona app --lan`, `--tls-cert` | Surrounding instructions and button labels |

## Tone and register

Write calm, direct, helpful UI copy without hype or marketing phrasing ([writing style](style.md)).

- **German (`de`):** Use friendly informal address ("du"), consistent with modern consumer desktop and mobile apps. Keep headings and buttons in sentence case (only capitalize the first word and nouns, per German orthography).
- **Other languages:** Pick one consistent register (usually informal singular for personal local software) and document it in your pull request description so future reviewers keep it uniform.

## XLIFF 2.0 format, context notes, and placeholders

Every file must use the OASIS XLIFF 2.0 namespace (`urn:oasis:names:tc:xliff:document:2.0`):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!-- Copyright the Tona contributors. -->
<!-- SPDX-License-Identifier: MIT -->
<xliff version="2.0" xmlns="urn:oasis:names:tc:xliff:document:2.0" srcLang="en" trgLang="de">
  <file id="tona-app">
    <notes>
      <note category="locale-name">German</note>
      <note category="locale-native-name">Deutsch</note>
    </notes>
    <unit id="nav.new_chat">
      <notes>
        <note category="context">Primary sidebar button and default title for starting a new chat. Keep concise (1-3 words).</note>
      </notes>
      <segment>
        <source>New chat</source>
        <target>Neuer Chat</target>
      </segment>
    </unit>
  </file>
</xliff>
```

Rules enforced by `app/internal/i18n/i18n_test.go` and `app/web/web_test.go`:

- Every `<unit id="...">` must include `<notes><note category="context">...</note></notes>` describing where the string appears and any length constraint.
- Every target catalog must have 100% unit ID parity with `en.xlf`, matching `<source>` text, and zero empty `<target>` values.
- Every `{placeholder}` token (such as `{count}`, `{version}`, or `{shortcut}`) must appear with the exact same spelling in `<source>` and `<target>`. You may reorder placeholders to fit target grammar.
- Every `data-i18n*` attribute in `app/web/index.html` must reference a key present in `app/locales/en.xlf`.

## Text expansion and layout verification

German, French, Spanish, and other European languages often expand 25% to 35% beyond English string length. Before opening a pull request:

1. Switch the app to your target language in `Settings -> Appearance -> Language` and inspect desktop (`1280x800`) and phone (`400x800`) viewports.
2. Check sidebar rows, filter strips, dialog footers, and segmented controls for clipping, wrapping, or horizontal overflow.
3. Run the automated Go and Playwright checks (including WCAG 2.2 AA contrast verification in Light and Dark):

```sh
GOMAXPROCS=2 scripts/go.sh -C app test -race -count=1 ./internal/i18n/... ./web/... ./internal/server/...
work/venv-ui/bin/python app/uitest/run.py --only i18n
```

Non-English `app/locales/*.xlf` files are exempt from `tools/gates/english.py`. Keep `app/locales/en.xlf`, Go code, JavaScript, comments, and documentation in plain US English.
