# Tona app design guide (v2)

Visual, spatial, shape, color, and component rules for `tona-app` (`app/web/`). Every layout stays anchored to a strict
4px/8px grid, unbroken alignment axes, concentric corner radii, a perceptual 12-step color scale, and quiet monoline
controls.

## 1. Ultra-Calm v2.1 design principles

1. **Unified App Shell + Minimal 44px Topbar + Flush-Aligned 12px Sheets (`y = 44px` Fluchtlinie).** On desktop
   (`>= 768px`), the `44px` minimal topbar, left sidebar/icon-rail, and Canvas gutter share ONE seamless app shell
   surface (`#f2f4f7` light / `#141518` Nordic Matte Graphite dark) with zero dividing wireframe lines between them. The
   topbar holds ONLY `[Sidebar Toggle] [tona]` on the left, **pure empty breathing space** in the center (no global
   search bar clutter), and borderless `[Canvas N]` + `...` on the right (on Chat view). Global search lives cleanly as
   a dedicated `Search` item (`Ctrl K`) in the sidebar below `+ New chat`. Elevated Chat, Search, Scheduled, Notes,
   Documents, Sources, Knowledge, Settings sheets and Canvas widget cards (`#ffffff` light / `#1c1d21` dark, `12px`
   radius) all start flush at `y = 44px` (`0px` vertical step).
2. **Surfaces over borders.** Separate workspace zones and elevated widgets using subtle tonal surface steps (`#ffffff`
   widgets on `#f4f5f7` light pane; `#161a23` widgets on `#0f1218` dark pane) and whisper-soft shadows rather than
   wireframe `1px` borders around every box. Topbar search, `Ctrl K`, `Canvas 2`, Calculator inputs, and widget cards
   stay borderless at rest and reveal their Ocean Teal focus halo only on `:focus-within`.
3. **Calm 2-column rhythm (auto-collapse rail).** When Canvas is closed, the full `236px` sidebar (without a redundant
   `Chats` row above `Recents`) sits beside a wide, centered reading column. When Canvas opens on desktop, the sidebar
   auto-collapses into a sleek `52px` icon rail so reading prose and Canvas widgets never get squeezed into three narrow
   columns. The topbar sidebar button toggles freely between `52px` and `236px`.
4. **Unbroken editorial prose.** Never punch holes in paragraphs with boxed citation pills. Render inline citations as
   clean, borderless colored links with quiet superscript indices (`Helios-9 Handbuch (S. 4)¹`) and place ONE calm,
   borderless `Sources` strip below the assistant reply.
5. **Progressive disclosure and AI-workbench Canvas.** Keep message action icons (`Copy`, `Save`, `Regenerate`, `Lock`),
   widget header icons (`History`, `Edit`, `...`), chart hover tooltips/readouts, chart export links, and Calculator
   `Copy` hidden (`opacity: 0`) at rest on desktop, fading in smoothly (`120ms`) on hover or focus (subtle `opacity:
   0.45` on touch). Canvas is the AI's calm output workbench: omit `by tona` / `by you` clutter and omit manual bottom
   `+ Add widget` / `+ Calculator` / `+ Clock` button bars (manual widget actions live inside the topbar `...` menu).
6. **Typographic restraint and zero AI slop.** Reserve `JetBrains Mono` strictly for code, formulas, numeric readouts,
   paths, filenames, and `Ctrl K`; keep metadata captions (`meteoblue.com · °C`, `1 by agent · 1 folder batch`) in quiet
   sans-serif. Never nest cards inside cards, never wash neutrals in pastel tints, never show permanent neon green
   status dots, and never place two competing primary focal blocks or two competing sidebar active states together.

## 2. Brand and logo rules

The sidebar and sign-in lockup use the exact `20x10` Tuna pixel geometry from `docs/brand/tona-logo-light.svg` with a
tight-cropped viewBox (`8 16 254 64`) rendered at `30px` height (`32px` on sign-in).

| Property | Previous (`viewBox 0 0 276 96`, `28px`) | v2 (`viewBox 8 16 254 64`, `30px`) |
|---|---|---|
| Vertical mark fill | 61% (38% empty margin) | 92% |
| Tuna mark height | `17.2px` (`1.45px` sub-pixel cells) | `27.6px` (`2.35px` crisp cells, +60%) |
| Light dorsal / body / fin | `#0e7c7b` / `#0f3b3e` / `#0a2a2d` | `#0a6f75` / `#0b3438` / `#072427` |
| Light belly contrast on rail | `#5ea6a7` (`2.6:1`) | `#2c7b82` (`4.5:1`) |
| Dark dorsal / body / belly / word | `#38bdf8` / `#22a6b3` / `#eef8fb` / `#eef1f4` | `#38bdf8` / `#22a6b3` / `#eef8fb` / `#f1f5f9` |

Do not pair orange, amber, or yellow UI chrome with the Tuna mark. Keep the canonical app icons (`tona-mark.svg` Nordic
Mist light tile and `tona-mark-dark.svg` Deep Navy dark tile) unchanged.

## 3. Spatial grid, proximity, and alignment axes

### Strict 4px / 8px token scale

All padding, gaps, heights, and layout insets use multiples of `4px`. Do not introduce arbitrary pixel values (`7px`,
`11px`, `13px`, `18px`).

| Token | Value | Role |
|---|---|---|
| `--sp-1` | `4px` | Title to subtitle, micro gaps, popover inner padding |
| `--sp-2` | `8px` | Icon to label, button gap, rail horizontal inset, composer CTA pad |
| `--sp-3` | `12px` | Inner card item gap, horizontal button/input padding, table row vertical pad |
| `--sp-4` | `16px` | Widget card padding, form grid gap, sidebar left alignment axis |
| `--sp-5` | `20px` | Column header horizontal inset, sidebar group separation |
| `--sp-6` | `24px` | Section-to-section spacing, chat message vertical gap |
| `--sp-8` | `32px` | Page horizontal padding, major section bands |
| `--sp-12` | `48px` | Top-level document/review deck vertical rhythm |

### Gestalt law of proximity (Inner <= Outer)

- Tightly couple related elements: label to input `6px` to `8px`, title to subtitle `4px`, icon to label `8px`.
- Separate distinct groups: form field to next field `16px`, section to section `24px` to `32px`.
- Keep container padding greater than or equal to inner gaps (for example, widget cards use `16px` padding and `12px`
  inner vertical gaps).

### Alignment axes (Fluchtlinien)

1. **Horizontal global command spine (`44px`).** One `44px` global topbar anchors the entire window. Below its `1px`
   hairline, all three columns start directly on a shared `16px` top content rhythm (`+ New chat` in the rail, borderless
   chat title in the main column, first widget card in Canvas) with zero redundant sub-headers.
2. **Sidebar vertical axis (`16px`).** Rail horizontal padding (`8px`) plus row left padding (`8px`) aligns navigation
   icons, `Recents` label, thread titles, and `Settings` icon onto one exact `16px` vertical line.
3. **Reading column to composer axis (`680px`).** Reading prose centers at `680px` max width. The floating composer has
   `712px` max width with `16px` horizontal padding (`712 - 2 * 16 = 680px`) so the textarea left edge aligns
   pixel-for-pixel with message prose above it.
4. **Form vertical axis.** Page title, tabs, section headings, labels, input left edges, and flat list filenames lock
   onto one left axis. Primary form actions align to the form right edge.
5. **Optical baseline alignment.** Center `16px` icons inside `20px` line-height boxes. Give icon-plus-label buttons
   asymmetric optical padding (`padding: 0 12px 0 10px` at `md`, `0 10px 0 8px` at `sm`).

## 4. Shape and corner radius architecture

Corner radius scales with element size and elevation depth. Structural edges stay `0px` sharp so floating interactive
surfaces read with clear depth against architectural borders.

| Tier | Token | Value | Use |
|---|---|---|---|
| Sharp / Structural | `--r-0` | `0px` | Full-height split panes, sidebar divider, table rows, hairline splits |
| Micro | `--r-xs` | `4px` | Keyboard shortcut caps (`Ctrl K`), inline code chips, checkboxes, chart bars |
| Controls | `--r-sm` | `8px` | Buttons, inputs, selects, sidebar rows, tooltips, composer send button |
| Containers | `--r-md` | `12px` | Canvas widget cards, popovers, dropdown menus, dialogs, code blocks |
| Primary focal | `--r-lg` | `16px` | Floating chat composer, user message bubbles, primary sheets |
| Pills (sparingly) | `--r-full` | `9999px` | Compact `24px` citation/metadata chips only; never primary buttons or cards |

### Concentric nesting formula

Nested rounded containers follow `R_inner = R_outer - Padding`:

- Floating composer (`16px` outer) with `8px` bottom/right padding -> `8px` Send button (`16 - 8 = 8px`).
- Segmented control track (`10px` outer) with `3px` padding -> `7px` active thumb (`10 - 3 = 7px`).
- Popover menu (`12px` outer) with `4px` padding -> `8px` menu rows (`12 - 4 = 8px`).

## 5. Perceptual 12-step color system (WCAG 2.2 AA+ and APCA Lc)

Both themes follow the 60-30-10 rule and Radix 12-step functional architecture: Steps 1–2 app backgrounds, Steps 3–5
interactive fills, Steps 6–8 structural and interactive borders, Steps 9–10 solid brand accents, Steps 11–12
high-contrast ink.

### Light mode (Crisp Architectural)

| Step | Token | Hex | Role | Contrast vs `--canvas` |
|---|---|---|---|---|
| S1 | `--canvas` | `#ffffff` | Primary reading and writing surface | Base |
| S1.5 | `--pane` | `#f8f9fb` | Collapsible Canvas pane | `1.05:1` |
| S2 | `--rail` | `#f3f4f6` | Full-height cool-neutral rail | `1.10:1` |
| S3 | `--surface` | `#eef0f3` | User message bubble, recessed tracks | `1.15:1` |
| S4 | `--hover` | `#e6e9ef` | Quiet row and icon hover | `1.20:1` |
| S5 | `--active` | `#ffffff` | Active sidebar item (`--active-border: #dce0e7`, `--shadow-sm`) | Base |
| S6 | `--line` | `#e2e5ea` | Hairline structural dividers | `1.3:1` |
| S7 | `--line-strong` | `#cbd2dc` | Composer, input, and secondary button borders | `1.5:1` |
| S8 | `--border-hover` | `#aeb8c6` | Hovered input and secondary control border | `2.0:1` |
| S9 | `--petrol` / `--cta` | `#0b353a` | Primary focal CTA, wordmark, inline code | `13.3:1` (APCA `Lc 103` w/ `#fff`) |
| S10 | `--petrol-hover` | `#0e4a50` | Primary CTA hover | `9.9:1` (APCA `Lc 95`) |
| A9 | `--teal` | `#0b7a80` | Focus rings (`rgba(11,122,128,0.16)`), active cues, prose links | `5.1:1` (APCA `Lc 75`) |
| D9 | `--danger` | `#be2620` | Destructive actions and errors (`hover: #9f1e19`) | `6.0:1` (APCA `Lc 78`) |
| G9 | `--success` | `#1a6b42` | Clean batch and verified states | `6.5:1` (APCA `Lc 82`) |
| S11a | `--muted` | `#5d6775` | Timestamps, shortcuts, metadata (`5.2:1` on rail) | `5.7:1` (APCA `Lc 79`) |
| S11b | `--ink-soft` | `#424b57` | Secondary text and list copy | `8.8:1` (APCA `Lc 90`) |
| S12a | `--ink-body` | `#1c222b` | Long-form assistant reading prose | `16.0:1` (APCA `Lc 103`) |
| S12b | `--ink` | `#0f1419` | Primary headings and strong ink | `18.5:1` (APCA `Lc 105`) |

### Dark mode (Nordic Matte Graphite)

Dark mode uses warm-neutral matte graphite surfaces (`#141518` unified app shell, `#1c1d21` elevated sheets and widgets)
paired with desaturated Nordic Petrol (`#1f6266`) and Sea-Glass Teal (`#5fa8ad`), avoiding cold navy-black glare and
electric sky-blue neon. Keep `+`, `✓`, `Canvas 2` badge counts, and Calculator `=` in calm neutral ink (`#b4bac6`);
reserve `#5fa8ad` strictly for clickable inline links, focus rings, and chart series 0.

| Step | Token | Value | Role |
|---|---|---|---|
| S1 | `--rail` / `--shell-bg` | `#141518` | Unified Matte Graphite app shell, topbar, and Canvas gutter |
| S2 | `--canvas` / `--sheet-bg` | `#1c1d21` | Elevated `12px` Chat, Scheduled, Notes, Settings, and Widget sheets |
| S3 | `--surface` | `#25272c` | User message bubble, borderless search, Calculator input, tracks |
| S4 | `--active` | `#2a2d34` | Active sidebar row |
| S5 | `--hover` | `#2c2f36` | Quiet row and icon hover |
| S6 | `--line` | `rgba(255,255,255,0.06)` | Ultra-quiet hairline dividers |
| S7 | `--line-strong` | `rgba(255,255,255,0.11)` | Form inputs and secondary borders |
| S9 | `--cta` | `#1f6266` | Primary CTA (`#f4f7f7` label, hover `#27757a`) |
| A9 | `--teal` | `#5fa8ad` | Clickable inline citation links, focus halo, chart series 0 |
| N9 | `--neutral-cue` | `#b4bac6` | Calm neutral `+`, `✓`, counts, and Calculator `=` |
| D9 | `--danger` | `#d97770` | Desaturated destructive text and errors |
| G9 | `--success` | `#6fb28f` | Desaturated forest sage for clean/verified states |
| S11a | `--muted` | `#707683` | Timestamps and quiet metadata |
| S11b | `--ink-soft` | `#9ea4b0` | Secondary text and list copy |
| S12a | `--ink-body` | `#d5d8df` | Long-form assistant reading prose |
| S12b | `--ink` | `#e5e7eb` | Primary headings (zero halation) |

### Chart and code syntax palettes

- **Charts (`--chart-0` to `--chart-5`):** Light `#0b353a`, `#0b7a80`, `#256388`, `#516c7d`, `#1a5a62`, `#64748b`; Dark
  `#5fa8ad` (Nordic Teal), `#8d98aa` (calm cool slate), `#4b828e`, `#6b7687`, `#7ab4b8`, `#a7b0be`.
- **Dark Tuna lockup:** Dorsal `#5fa8ad`, mid `#33747a`, fin `#235257`, belly `#a7d1d4`, eye `#8de2c8`, wordmark `#e5e7eb`.
- **Code syntax:** Light `--tok-kw: #0b353a`, `--tok-str: #1a6b42`, `--tok-com: #5d6775`, `--tok-num: #7d3e1e`,
  `--tok-fn: #0b6675`, `--tok-type: #52387d`; Dark `--tok-kw: #7ab4b8`, `--tok-str: #82be9b`, `--tok-com: #707683`,
  `--tok-num: #cca378`, `--tok-fn: #88aec9`, `--tok-type: #b59fd1`.

## 6. Typography and elevation

- **Fonts (self-hosted, SIL OFL 1.1):**
  - **UI and prose:** `IBM Plex Sans` (`400` to `600`, sentence case, self-hosted `.woff2` under `app/web/fonts/`).
  - **Wordmark, code, and readouts:** `JetBrains Mono` (`400` to `700`, self-hosted `.woff2`/`.ttf`, `font-variant-numeric:
    tabular-nums`). Reserve monospace strictly for the `tona` wordmark, fenced/inline code, formulas, numeric readouts,
    file paths, filenames, and keyboard shortcuts (`Ctrl K`). Keep prose metadata captions in `IBM Plex Sans`.
- **Scale:** Page title `20px` to `24px` (`600`, `-0.02em`), section heading `18px` (`600`, `-0.02em`), reading prose
  `15px` (`400`, `1.65` line height), UI controls/navigation `13.5px` (`450` to `600`), metadata `12px` to `13px`.
- **Elevation ladder (Light):**
  - `L0` unified app shell (`#f2f4f7`, no shadow).
  - `L1` flush elevated sheets and Canvas widgets (`#ffffff`, `12px` radius, `0 1px 2px rgba(15, 23, 42, 0.05), 0 0 0 1px rgba(15, 23, 42, 0.045)`).
  - `L2` floating composer (`#ffffff`, `16px` radius, `0 2px 10px rgba(15, 23, 42, 0.045), 0 0 0 1px rgba(15, 23, 42, 0.08)`).
  - `L3` popovers, drawers, and dialogs (`0 10px 28px rgba(15, 23, 42, 0.10), 0 2px 6px rgba(15, 23, 42, 0.05)`).

## 7. Component primitives and pairing rules

### Button system

Four variants plus Icon Button, three desktop sizes (`sm: 28px`, `md: 32px`, `lg: 36px`; `>= 44px` on phone), `8px`
radius (`--r-sm`).

| Variant | Visual style | Allowed usage |
|---|---|---|
| Primary | Solid `--cta` fill, `#ffffff` label | At most 1 per view, pane, or dialog (`Send`, `Start job`, `Save`) |
| Secondary | `--canvas` fill, `1px solid --line-strong`, `--shadow-sm` | Paired beside Primary (`Cancel`, `Test on 3 samples`, `Copy`) |
| Ghost | Borderless idle, `--surface` hover fill | Toolbars, widget footers (`Export`, `Save to note`), quiet dismissals |
| Danger | Ghost-danger text in menus; solid `--danger` fill in dialogs | Destructive actions only (solid fill reserved for final confirmation) |
| Icon Button | `28px` (`sm`) or `32px` (`md`) square, `16px` `1.5px` SVG | Widget headers, message actions, `...` overflow, pane close |

### Fixed control specs

- **Inputs and selects:** `36px` desktop height (`44px` phone, `16px` font size on phone to prevent iOS zoom), `8px`
  radius, `1px solid --line-strong`. Matches `lg` (`36px`) buttons on one horizontal baseline.
- **Segmented controls:** Recessed `--surface` track (`10px` radius, `3px` padding) with elevated `--active` thumb
  (`7px` concentric radius, `--shadow-sm`).
- **Sidebar and list rows:** Borderless `32px` rows, `8px` radius, `16px` left alignment axis, strictly one active fill
  in the sidebar at a time, no redundant `Chats` row above `Recents`. Auto-collapses to a `52px` icon rail whenever the
  right Canvas pane is open on desktop; expands to `236px` when Canvas is closed or toggled via the topbar button.
- **Widget cards and page sections:** Canvas widgets use `12px` radius, `16px` padding, `12px` inner gap, pure tonal
  elevation (`#ffffff` on `#f4f5f7` light / `#161a23` on `#0f1218` dark) without wireframe borders, no `by tona` / `by
  you` author badges, no manual bottom add-widget bars, and hover-revealed icon/footer/tooltip controls. Page views
  (such as Scheduled) use flat hairline-divided sections with zero nested cards.
- **Unbroken prose citations (`app/web/citations.css`):** Inside reading prose, inline document and note deep-links
  (`.doc-link-chip`, `.note-link-chip`) render as borderless Ocean Teal (`#0b7a80` light) / Sea-Glass Teal (`#5fa8ad`
  dark) inline links with a soft `--surface` hover tint rather than boxed pills punching holes in paragraphs. Below the
  reply sits one calm, borderless `Sources` row (`.cite-chip`) using tonal `--surface` fills; clicking a document
  citation opens Documents and highlights the cited page (`.doc-page.is-cited`).
- **Unified pane dropzone and source chips (`app/web/dropzone.css`):** Chat, Notes, Documents, and Sources share one
  pane-scoped drop overlay (`app/web/js/drop-overlay.js`) with `dragDepth` reference counting, `12px` container radius,
  a translucent `--canvas` surface, and a `1.5px dashed --teal` border. Portable Markdown links to
  `/api/sources/<id>/original` render as clickable borderless tonal `.source-chip` buttons (`8px` radius) that download
  the stored original through authenticated `fetch`.

### Minimal 44px topbar and dedicated Search page

- **Minimal 44px topbar (zero center clutter):** Holds `[Sidebar Toggle] [tona 25px cropped lockup]` on the left, empty
  breathing space in the center, and `[Canvas N]` + `...` on the right (Chat view only). No duplicate logo header in the
  rail and no duplicate `Canvas N widgets x` bar inside desktop Canvas (phone full-screen Canvas sheet keeps its own
  close header).
- **Dedicated Search page (`Search` in sidebar + `Ctrl K`):** Clicking `Search` (below `+ New chat`, with magnifying
  glass icon in both the `236px` rail and `52px` icon rail) or pressing `Ctrl K` opens the dedicated List-First Search
  sheet (`padding: 32px 40px`) with a `42px` recessed search input, `All | Chats | Notes | Documents | Sources` filters,
  and flat hairline-divided results.

### All 8 workspace screen patterns

Every screen renders inside the same Unified App Shell (`#f2f4f7` light, `#141518` dark), minimal `44px` topbar, and
flush `y = 44px` `12px`-rounded elevated sheet (`#ffffff` light, `#1c1d21` dark):

1. **Chat + Canvas:** Centered `680px` editorial reading stream with unbroken inline prose citations and hover-revealed
   actions, floating `16px` composer (`8px` concentric send button), and AI-workbench Canvas widgets (`12px` cards, no
   duplicate sub-header, no bottom add-widget bar). Opening Canvas auto-collapses the sidebar from `236px` to a `52px`
   icon rail.
2. **Search (List-First Skeleton):** `padding: 32px 40px` flush sheet; `Search` heading + count, `42px` recessed search
   input, borderless `All | Chats | Notes | Documents | Sources` filters, and flat hairline-divided match rows.
3. **Scheduled (List-First Skeleton):** `padding: 32px 40px` flush sheet; header (`Scheduled` + count left, Bell quiet
   hours popover + `+ New job` Primary CTA right), borderless `All | Reminders | Folder batches` filters, flat `1px`
   hairline job list with hover actions. Creation form and 3-sample preview open in a `460px` slide-over drawer.
4. **Notes (2-Zone Editorial Split):** `228px` subtle tonal hierarchical page tree on the left (`+` new page button,
   clean ellipsis truncation) paired with a `680px` centered Markdown editor on the right (quiet breadcrumb, `Lock
   scope`, `Ask AI`, `...` top-right controls, borderless linked source strip below the `24px` title).
5. **Documents (List-First Skeleton):** Pixel-identical `32px 40px` left/right Fluchtlinien as `Scheduled`; header
   (`Documents` + count left, search icon + `+ Upload` right), `All | Invoices | Contracts | Manuals` filters, flat
   scannable 4-column table (`Document`, `Category`, `Date`, `Amount` in `tabular-nums`, quiet lock icon when isolated).
   Clicking a row opens a `460px` extracted metadata and preview drawer.
6. **Sources (List-First Skeleton):** Pixel-identical `32px 40px` Fluchtlinien; header (`Sources` + count left, `+ Add
   file` right), `All | Files | Web | Audio` filters, flat rows showing type icon, filename, linked chat/note usage,
   quiet `This chat only` lock cue when isolated, and hover actions (`Open`, `Copy link`, `Delete`).
7. **Knowledge (Graph + Inspector):** Full-sheet dot-grid SVG graph canvas (Petrol and Ocean Teal concentric scopes,
   dashed superseded history arrows) with floating borderless layer filters top-left, zoom controls bottom-left, and a
   `296px` right-hand node inspector panel displaying entity summary, linked sources, and Lookback v2 history.
8. **Settings (2-Column Apple/Linear Layout):** Quiet `212px` left category list (`Appearance`, `Models & Engine`,
   `Notifications`, `Web Search & Privacy`, `About & Licenses`) paired with a single `600px` max-width right column of
   flat hairline-divided rows (concentric segmented controls, crisp toggle switches, zero nested boxes).

### Pairing matrix (Do / Don't)

| Context | Do | Don't |
|---|---|---|
| Form / dialog footer | `Secondary` + `Primary`, right-aligned | Two `Primary` buttons side-by-side |
| Widget header & footer | `28px` Ghost icon buttons + `...` overflow | Underlined link clusters (`Edit History Up Delete`, `SVG PNG`) |
| Chat header | Title + Canvas toggle + `...` overflow | Exposed `Rename` and `Delete` text buttons |
| Multi-section pages | Flat sections separated by `1px` hairlines | Cards nested inside cards (bordered samples inside a bordered card) |
| Sidebar active state | Exactly 1 active row (`Recents` OR section nav) | Both `Chats` and a `Recents` row highlighted together |
| Idle composer | Neutral `--line-strong` border + `--shadow-md`; teal halo only on `:focus-within` | Permanent bright teal box border while idle |
| Inline links | Underlined text inside reading prose only | Underlined text in toolbars, cards, or headers |

## 8. Motion, accessibility, and engineering gates

- **Motion:** `100ms` to `150ms` transitions (never over `200ms`) on GPU-friendly properties (`transform`, `opacity`,
  `color`, `background-color`, `border-color`). Respect `prefers-reduced-motion`.
- **Accessibility:** Full keyboard navigation (`Ctrl K`, `:focus-visible` `2px solid var(--teal)`), ARIA landmarks,
  WCAG 2.2 AA+ and APCA Lc text targets, `>= 44px` phone touch targets, `16px` phone inputs, zero horizontal overflow.
- **Strict CSP (`app/web/`):** Zero inline scripts, zero inline styles, zero `innerHTML`.
- **Mandatory visual verification:** Render every UI change in Playwright Chromium across desktop (`1280x800`), canvas
  open (`1280x800`), compact (`900x720`), and phone (`400x820`), inspect every screenshot directly, and fix all defects
  before review.
