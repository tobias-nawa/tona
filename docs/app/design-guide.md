# Tona app design guide

Visual and interaction rules for `tona-app` (`app/web/`): a crisp, white desktop and web workspace grounded in neutral
surfaces, the canonical light-mode Tuna logo (`docs/brand/tona-logo-light.svg`), `Schibsted Grotesk`, and
`JetBrains Mono`.

## Spatial concept

1. **One full-height sidebar, no global topbar.** On desktop (`>= 768px`), a `244px` neutral `#f7f7f8` rail runs from
   top to bottom with a `1px` `#e9e9ec` edge. It holds the Tuna logo at the top, a single borderless navigation list
   (`New chat`, `Search`, `Notes`, `Sources`, `Scheduled`), the `Recents` list, and a quiet `Settings` footer (show
   connection status only when the engine is offline or needs action). Never stack a global topbar across the top of
   the app over per-column headers.
2. **Maximum white reading space.** The main column is `#ffffff` with a quiet, borderless `48px` header (title, `...`
   menu for secondary actions like Rename and Delete, and a single canvas toggle when a document is attached). Keep
   reading prose centered around `680px` max width at `15px` (`1.65` line height).
3. **Collapsible document canvas.** Keep the right-hand canvas closed by default so conversations stay wide and legible.
   Open it side-by-side (`44%` width, `320px` to `520px`) on click from an inline document card or the header button.
4. **Integrated composer.** Place file attach, microphone dictation, the model selector, and the 4-level thinking effort
   selector (`Off`, `Low`, `Medium`, `High`, persisted under `tona_thinking_effort`) quietly inside the bottom row of the
   floating composer, paired with the one primary Petrol send action on the right.

## Color rules (60-30-10, WCAG 2.2 AA+)

- **60% achromatic neutral surfaces:** pure `#ffffff` main canvas and true neutral `#f7f7f8` / `#f3f3f5` secondary
  surfaces. Never wash backgrounds, borders, or message bubbles in pale teal or pastel green tints.
- **30% sharp typographic contrast:** near-black `#111214` primary text, neutral `#525760` secondary text, `#8a8f99`
  metadata, and crisp `1px` neutral borders (`#e9e9ec`, `#d8d9de`).
- **10% bold brand accents (derived directly from `tona-logo-light.svg`):**
  - Deep Petrol `#0f3b3e` for the primary send action, wordmark, and active brand emphasis. Never place two heavy dark
    Petrol blocks next to each other (such as a dark `New chat` button directly above a dark active chat row).
  - Signal Teal `#0e7c7b` for focus rings, links, `+` icon, active counts, and quiet status cues.
  - Zero neon mint (`#34d399`), orange, amber, or yellow in light UI chrome (bright mint belongs only to the 1-pixel
    eye inside the Tuna mark, never as a UI dot or badge on white).

| Token | Value | Role |
|---|---|---|
| `--canvas` | `#ffffff` | Primary reading and writing surface |
| `--rail` | `#f7f7f8` | Full-height navigation rail and subtle code/panel fills |
| `--surface` | `#f3f3f5` | Borderless user message tint and hover/active fills |
| `--hover` | `#ececef` | Quiet row and icon hover |
| `--active` | `#e8e9ec` | Active sidebar item fill |
| `--line` | `#e9e9ec` | Hairline structural dividers |
| `--line-strong` | `#d8d9de` | Composer and interactive control borders |
| `--ink` | `#111214` | Primary headings and body text |
| `--ink-soft` | `#4a4e56` | Secondary copy and list text |
| `--muted` | `#7b808a` | Timestamps, shortcuts, and quiet metadata |
| `--petrol` | `#0f3b3e` | Primary focal action (send button), wordmark, inline code ink |
| `--teal` | `#0e7c7b` | Focus rings (`rgba(14, 124, 123, 0.12)` halo), links, icons, status |
| `--danger` | `#c42b23` | Destructive actions and errors |

## Dark theme (Calm Studio Dark)

Dark mode (`app/web/dark.css`) uses matte graphite neutrals (`#111317` canvas, `#171a20` rail, `#14171d` secondary panes, `#181c23` and `#1c2028` elevated surfaces) paired with `rgba(255, 255, 255, 0.08)` hairlines, `#eef1f4` primary text, `#9aa3ae` secondary copy, and maritime accents harmonized with the `D1 Deep Navy` mark (`#1c6e8c` primary CTA with `#ffffff` labels, `#38bdf8` and `#5ec8e5` active highlights).

- **Appearance switcher:** Settings provides a three-way `System | Light | Dark` control persisted under `localStorage` key `tona_theme` (default `System`, tracking `prefers-color-scheme: dark` live).
- **Zero white flash under strict CSP:** An external synchronous script (`/js/theme-init.js`) sets `data-theme` on `<html>` before stylesheets paint, paired with native `@media (prefers-color-scheme: dark)` rules and zero inline scripts.
- **Adaptive favicon and wordmark:** `/icon.svg` (`E2 Nordic Mist Crisp`) and `/icon-dark.svg` (`D1 Deep Navy`) switch via `<link rel="icon" media="(prefers-color-scheme: dark)">`, and the sidebar/sign-in SVG wordmark adapts through CSS classes.
- **Chart palette (`app/web/charts.css`):** Canvas chart widgets use CSS custom properties (`--chart-0` to `--chart-5`: Petrol `#0f3b3e`, Signal Teal `#0e7c7b`, and slate tones in light mode; `#38bdf8`, `#22a6b3`, `#5ec8e5`, and slate tones in dark mode) with pure DOM SVG elements (strict CSP, zero inline styles), pure-SVG floating hover tooltips with vertical crosshairs on line charts, and source/sheet attribution above the quiet `SVG | PNG | Insert into note` footer.
- **Code syntax palette (`app/web/code.css`):** Fenced code blocks highlight tokens with a single-pass DOM tokenizer (`app/web/js/code-highlight.js`) using high-contrast editorial token variables (`--tok-kw`, `--tok-str`, `--tok-com`, `--tok-num`, `--tok-fn`, `--tok-type`, `--tok-key`, `--tok-op`, `--tok-add`, `--tok-del`) tuned for both Light and Calm Studio Dark, alongside the hover/focus `Send to canvas` action on assistant messages.
- **Knowledge graph (`app/web/graph.css`):** The Knowledge view renders concentric scopes, files, and Lookback v2 entries as pure DOM SVG nodes (`createElementNS`, strict CSP) over an achromatic dot-grid canvas (`#ffffff` light / `#111317` dark), paired with dashed superseded history arrows and a collapsible right-hand inspector drawer.
- **Per-item scope isolation, update banner, and About & Licenses (`app/web/scope-updates.css`):** Chat rows, attachment chips, notes, sources, and documents offer a quiet `1.5px` monoline padlock toggle (`aria-pressed`, showing `This chat only`, `This note only`, `This document only`, or `This source only` when active) to isolate an item from shared search; a dismissible top update banner appears only when cached `state.json` reports a newer release; and Settings includes an About & Licenses section with the local-workspace notice and expandable third-party licenses.
- **Canvas calculator (`app/web/canvas-calc.css`):** Each chat maintains at most one persistent Calculator canvas widget with a single-line formula input, live `tabular-nums` result preview, one-click `Copy` button, clickable history rows (newest first), and a quiet `+ Calculator` button beside `+ Add widget`.
- **Canvas clock widget (`app/web/canvas-clock.css`):** Clock widgets render a 3-way segmented control (`Timer`, `Stopwatch`, `Alarm`), a `JetBrains Mono` `tabular-nums` digital readout, a native `<progress>` bar for countdowns (zero inline styles), a scrollable lap list, and a calm left-accented completion banner with `Dismiss` and `Restart` actions, paired with a quiet `+ Clock` button beside `+ Add widget`.
- **Document and note citation chips (`app/web/citations.css`):** Assistant replies with cited documents or notes show a quiet horizontal-wrap strip of clickable neutral pills (`.cite-chip`) directly below the message body and above the action row, paired with inline Markdown deep-link chips (`.doc-link-chip`, `.note-link-chip`) rendered through pure DOM nodes (strict CSP). Clicking a document citation opens the Documents tab and highlights the cited page (`.doc-page.is-cited`); clicking a note citation opens the Notes tab on that page.
- **Unified dropzone and attachment chips (`app/web/dropzone.css`):** Chat, Notes, Documents, and Sources share one pane-scoped drop overlay (`app/web/js/drop-overlay.js`) with `dragDepth` reference counting, a translucent neutral surface, a `1.5px dashed` `--teal` border, and a centered monoline upload icon. Portable Markdown links to `/api/sources/<id>/original` render as clickable `.source-chip` buttons that download the stored original through authenticated `fetch`.

## Anti-AI-slop rules

- **No washed-out pastel tinting** across neutral surfaces or borders.
- **No neon mint or emerald status dots** (`#34d399`, Tailwind `emerald-400`) on white or light surfaces. Do not show
  permanent healthy-state indicators; surface status only when something is offline or needs attention.
- **No bordered button chrome bars** (`[Search] [Scheduled] [Settings]` boxes in a topbar). Use borderless nav rows
  with `1.5px` monoline SVG icons.
- **No decorative pills, vanity badges, or card-in-card nesting** (no `Local`, `Runs on this PC`, `Private`, `v3 saved`,
  or colored status dots next to document titles). Users already know Tona runs locally.
- **No emoji as UI icons**, no purple gradients, no glassmorphism, no decorative drop shadows on flat cards.
- **Code copy buttons never overlap code:** place the language label and `Copy` control in their own quiet top row
  inside the code block, never `position: absolute` over `<pre>` lines.

## Typography, motion, and engineering rules

- **Fonts:** `Schibsted Grotesk` (`400` to `600`, tight `-0.015em` headings, sentence case) and `JetBrains Mono` with
  `font-variant-numeric: tabular-nums` for shortcuts, code, counts, and rates.
- **Spacing and radii:** 4px/8px grid. `7px` radius for nav rows and icon buttons, `9px` to `10px` for send buttons and
  code blocks, `16px` only for the floating composer and user message bubbles.
- **Motion:** Transitions stay between `100ms` and `150ms` (never over `200ms`), animating only GPU-friendly properties
  (`transform`, `opacity`, `color`, `background-color`, `border-color`). Respect `prefers-reduced-motion`.
- **Accessibility and CSP:** Full keyboard navigation (`Ctrl+K`, `:focus-visible`), ARIA landmarks, WCAG 2.2 AA+
  contrast, and strict CSP (zero inline scripts, zero inline styles, zero `innerHTML`).
- **Phone (`360px` to `430px`):** Rail collapses into a slide-over drawer behind a header menu button (hidden on
  desktop), canvas opens full-width, `>= 44px` touch targets, `16px` inputs (no iOS zoom), zero horizontal overflow.

## Visual verification (mandatory before every review)

Follow the `app-design` skill (`tools/agent_files/app-design.md`): render every UI change in real Chromium/Playwright
at desktop (`1280x800`), compact (`900x720`), and phone (`400x820`) plus open-panel states, inspect every screenshot
yourself, and fix every layout, truncation, overlap, or contrast defect before showing the result or opening a PR.
