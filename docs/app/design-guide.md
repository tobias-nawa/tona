# Tona app design guide (v2.2)

Visual, spatial, shape, color, and component rules for `tona-app` (`app/web/`). Every layout stays anchored to a strict
4px/8px grid, unbroken alignment axes, concentric corner radii, a unified Ocean-Navy / Steel-Blue perceptual color
scale, automated WCAG 2.2 AA contrast verification, and quiet monoline controls.

## 1. Ultra-Calm v2.2 design principles

1. **Unified App Shell + Minimal 44px Topbar + Flush-Aligned 12px Sheets (`y = 44px` Fluchtlinie).** On desktop
   (`>= 768px`), the `44px` minimal topbar, left sidebar/icon-rail, and Canvas gutter share ONE seamless app shell
   surface (`#f2f4f7` light / `#141518` Nordic Matte Graphite dark) with zero dividing wireframe lines between them. The
   topbar holds ONLY `[Sidebar Toggle] [tona]` on the left, empty breathing space in the center (no global search bar
   clutter), and borderless `[Canvas N]` + `...` on the right (on Chat view). Global search lives as a dedicated
   `Search` item (`Ctrl K`) in the sidebar below `+ New chat`. Elevated Chat, Search, Scheduled, Notes, Documents,
   Sources, Knowledge, Settings sheets and Canvas widget cards (`#ffffff` light / `#1c1d21` dark, `12px` radius) all
   start flush at `y = 44px` (`0px` vertical step).
2. **Surfaces over borders.** Separate workspace zones and elevated widgets using subtle tonal surface steps (`#ffffff`
   sheets on `#f2f4f7` light shell; `#1c1d21` sheets on `#141518` dark shell) and whisper-soft shadows rather than
   wireframe `1px` borders around every box. Topbar controls, `Ctrl K`, `Canvas 2`, Calculator inputs, and widget cards
   stay borderless at rest and reveal their Ocean Steel Blue focus halo (`--teal-ring`) only on `:focus-within`.
3. **Calm 2-column rhythm (auto-collapse rail).** When Canvas is closed, the full `236px` sidebar (without a redundant
   `Chats` row above `Recents`) sits beside a wide, centered reading column. When Canvas opens on desktop, the sidebar
   auto-collapses into a `52px` icon rail so reading prose and Canvas widgets never get squeezed into three narrow
   columns. The topbar sidebar button toggles freely between `52px` and `236px`.
4. **Full-pane inline workspaces over stacked modals.** When a workflow replaces the current list or detail view (such
   as Reorganize, multi-step reviews, or full-page Search), render it as a full-pane inline workspace inside the main
   sheet rather than stacking modals on top of modals. Reserve dialogs for short, focused confirmations or quick edits.
5. **Unbroken editorial prose and calm alerts.** Never punch holes in paragraphs with boxed citation pills. Render
   inline citations as clean, borderless colored links with quiet superscript indices (`Helios-9 Handbuch (S. 4)¹`) and
   place ONE calm, borderless `Sources` strip below the assistant reply. Style notices and alert banners with a neutral
   `--surface` fill plus a crisp `3px` left accent bar (`--teal`, `--petrol`, or `--danger`) instead of pastel pink or
   amber background washes.
6. **Progressive disclosure and AI-workbench Canvas.** Keep message action icons (`Copy`, `Save`, `Regenerate`, `Lock`),
   widget header icons (`History`, `Edit`, `...`), chart hover tooltips/readouts, chart export links, and Calculator
   `Copy` hidden (`opacity: 0`) at rest on desktop, fading in smoothly (`120ms`) on hover or focus (subtle `opacity:
   0.85` on touch). Canvas is the AI output workbench: omit `by tona` / `by you` clutter and omit manual bottom
   `+ Add widget` / `+ Calculator` / `+ Clock` button bars (manual widget actions live inside the topbar `...` menu).
7. **Typographic restraint and zero AI slop.** Reserve `JetBrains Mono` strictly for code, formulas, numeric readouts,
   paths, filenames, and `Ctrl K`; keep metadata captions in quiet sans-serif. Never nest cards inside cards, never
   wash neutrals in pastel tints, never show permanent neon green status dots, and never place two competing primary
   focal blocks or two competing sidebar active states together.

## 2. Brand and logo rules

The sidebar topbar and sign-in lockup use the exact `20x10` Tuna pixel geometry with a padded viewBox
(`8 14 256 68`, `overflow: visible`) rendered at `26px` height in the topbar (`32px` on sign-in). Both Light and Dark
themes use the exact same iconic Ocean-Blue App-Icon Tuna palette inside `<g class="tuna-fish">` so the brand mark
matches the app icon everywhere without switching hue between themes.

| Token | Light value | Dark value | Role |
|---|---|---|---|
| `--tuna-top` | `#38bdf8` | `#38bdf8` | Dorsal pixels (brand mark only, never UI chrome) |
| `--tuna-mid` | `#22a6b3` | `#22a6b3` | Mid-body pixels |
| `--tuna-fin` | `#177b88` | `#177b88` | Pectoral fin pixels |
| `--tuna-belly` | `#f4fbff` | `#eef8fb` | Crisp light belly pixels |
| `--tuna-eye` | `#0c1829` | `#0c1829` | Deep navy eye pixel |
| `--tuna-word` | `#102a43` | `#f1f5f9` | `tona` monospace wordmark |
| `--tuna-shadow` | `drop-shadow(0 1.4px 2px rgba(10,42,68,0.44)) drop-shadow(0 0.5px 0.7px rgba(10,42,68,0.30))` | `drop-shadow(0 0 3px rgba(145,205,245,0.28)) drop-shadow(0 1.5px 1.8px rgba(2,7,16,0.68))` | App-icon depth shadow / rim highlight on `.tuna-fish` |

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

1. **Horizontal global command spine (`44px`).** One `44px` global topbar anchors the entire window. Below it, all
   columns start flush at `y = 44px` (`0px` step) with zero redundant sub-headers.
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
| Pills (sparingly) | `--r-full` | `9999px` | Compact `24px` status/metadata chips only; never primary buttons or cards |

### Concentric nesting formula

Nested rounded containers follow `R_inner = R_outer - Padding`:

- Floating composer (`16px` outer) with `8px` bottom/right padding -> `8px` Send button (`16 - 8 = 8px`).
- Segmented control track (`10px` outer) with `3px` padding -> `7px` active thumb (`10 - 3 = 7px`).
- Popover menu (`12px` outer) with `4px` padding -> `8px` menu rows (`12 - 4 = 8px`).

## 5. Unified Ocean-Navy / Steel-Blue color system (WCAG 2.2 AA+)

Both themes follow the 60-30-10 rule and Radix 12-step functional architecture inside one coherent Ocean-Navy and
Steel-Blue family so UI controls harmonize with the blue Tuna mark. Every text token and `input::placeholder` /
`textarea::placeholder` achieves at least `4.5:1` contrast on every surface where it appears (enforced automatically by
`app/uitest/contrast.py`).

### Light mode (Crisp Architectural Ocean-Navy)

| Step | Token | Hex | Role | Contrast vs `--canvas` |
|---|---|---|---|---|
| S1 | `--canvas` / `--sheet-bg` | `#ffffff` | Primary elevated sheets and reading surface | Base |
| S2 | `--shell-bg` / `--rail` | `#f2f4f7` | Unified app shell, topbar, rail, Canvas gutter | `1.10:1` |
| S3 | `--surface` | `#eef1f5` | User message bubble, recessed search, tracks | `1.13:1` |
| S4 | `--hover` | `#e8ecf2` | Quiet row and icon hover | `1.19:1` |
| S5 | `--active` / `--active-soft` | `#ffffff` / `#eef2f7` | Active sidebar item (`--shadow-sm`) and cool-neutral active fills | Base |
| S6 | `--line` | `rgba(15, 23, 42, 0.07)` | Hairline structural dividers | Subtle |
| S7 | `--line-strong` | `rgba(15, 23, 42, 0.13)` | Composer, input, and secondary button borders | Subtle |
| S8 | `--border-hover` | `rgba(15, 23, 42, 0.22)` | Hovered input and secondary control border | Subtle |
| S9 | `--petrol` / `--cta` | `#102a43` | Primary focal CTA (`#ffffff` ink, `14.6:1`), wordmark, inline code | `14.6:1` |
| S10 | `--petrol-hover` / `--cta-hover` | `#183b5c` | Primary CTA hover (`#ffffff` ink, `11.6:1`) | `11.6:1` |
| A9 | `--teal` | `#1270a8` | Interactive accent: inline links, focus halo (`rgba(18, 112, 168, 0.18)`), active cues | `5.37:1` (`4.74:1` on surface) |
| D9 | `--danger` | `#be2620` | Destructive actions and errors (`hover: #9f1e19`) | `6.02:1` |
| G9 | `--success` | `#1a6b42` | Verified and filed states | `6.51:1` |
| S11a | `--faint` / `--placeholder` | `#5b6776` | Input placeholders and shortcut hints (`5.08:1` on surface) | `5.76:1` |
| S11b | `--muted` | `#505d6d` | Timestamps, metadata, column headers (`5.93:1` on surface) | `6.71:1` |
| S11c | `--ink-soft` / `--ink-2` | `#394656` | Secondary text and list copy | `9.61:1` |
| S12a | `--ink-body` | `#1b2431` | Long-form assistant reading prose | `15.6:1` |
| S12b | `--ink` | `#0f1722` | Primary headings and strong ink | `18.0:1` |

### Dark mode (Nordic Matte Graphite + Steel Sky)

Dark mode keeps neutral matte graphite surfaces (`#141518` unified app shell, `#1c1d21` elevated sheets, `#25272d`
surfaces) paired with Ocean Navy (`#1d557a`) for the Primary CTA and calm desaturated Steel Sky (`#64a8d8`) for
interactive accents. Never use `#38bdf8` on UI chrome: `#38bdf8` belongs exclusively to the Tuna brand mark. Keep `+`,
checkmarks, badge counts, and Calculator `=` in calm neutral ink (`--neutral-cue: #b8c0cc`).

| Step | Token | Value | Role | Contrast vs `--canvas` |
|---|---|---|---|---|
| S1 | `--shell-bg` / `--rail` | `#141518` | Unified Matte Graphite app shell, topbar, and Canvas gutter | Base |
| S2 | `--canvas` / `--sheet-bg` | `#1c1d21` | Elevated `12px` Chat, Scheduled, Notes, Documents, Settings, and Widget sheets | Base |
| S3 | `--surface` / `--input-bg` | `#25272d` | User message bubble, borderless search, form inputs, tracks | Tonal step |
| S4 | `--active` / `--active-soft` | `#262932` / `#232730` | Active sidebar row and cool-neutral selection fill | Tonal step |
| S5 | `--hover` | `#2c2f36` | Quiet row and icon hover | Tonal step |
| S6 | `--line` | `rgba(255, 255, 255, 0.06)` | Ultra-quiet hairline dividers | Subtle |
| S7 | `--line-strong` | `rgba(255, 255, 255, 0.11)` | Form inputs and secondary borders | Subtle |
| S9 | `--cta` | `#1d557a` | Primary CTA (`#f3f7fa` ink, `7.41:1`; hover `#256894`, `5.59:1`) | Solid CTA |
| A9 | `--teal` | `#64a8d8` | Clickable inline links, focus halo (`rgba(100, 168, 216, 0.24)`), chart series 0 | `6.52:1` (`5.78:1` on surface) |
| N9 | `--neutral-cue` | `#b8c0cc` | Calm neutral `+`, checkmarks, counts, and Calculator `=` | `9.18:1` |
| D9 | `--danger` | `#e87a75` | Desaturated destructive text and errors (`--danger-bg: #a83c36` w/ `#fff`, `6.24:1`) | `5.99:1` |
| G9 | `--success` | `#63b389` | Desaturated sage green for clean/verified states | `6.69:1` |
| S11a | `--faint` / `--placeholder` | `#909aad` | Input placeholders and shortcut hints (`5.27:1` on `#25272d`) | `5.94:1` |
| S11b | `--muted` | `#a1abb9` | Timestamps and quiet metadata (`6.43:1` on `#25272d`) | `7.25:1` |
| S11c | `--ink-soft` / `--ink-2` | `#c4cbd6` | Secondary text and list copy | `10.3:1` |
| S12a | `--ink-body` | `#d6dbe3` | Long-form assistant reading prose | `12.1:1` |
| S12b | `--ink` | `#e5e8ee` | Primary headings (zero halation) | `13.7:1` |

### Chart and code syntax palettes

- **Charts (`--chart-0` to `--chart-5`, `app/web/charts.css` and `app/internal/charts/spec.go`):** Light `#102a43`,
  `#1270a8`, `#2d5f8b`, `#516c7d`, `#1c4e73`, `#64748b`; Dark `#64a8d8`, `#8d98aa`, `#4a85b0`, `#768396`, `#84bde3`,
  `#a7b3c4`.
- **Code syntax (`app/web/code.css`):** Light `--tok-kw: #102a43`, `--tok-str: #1a6b42`, `--tok-com: #505d6d`,
  `--tok-num: #7d3e1e`, `--tok-fn: #1270a8`, `--tok-type: #52387d`; Dark `--tok-kw: #7db8e2`, `--tok-str: #82be9b`,
  `--tok-com: #909aad`, `--tok-num: #d4ab82`, `--tok-fn: #89c0e6`, `--tok-type: #b9a4d6`.

## 6. Typography and elevation

- **Fonts (self-hosted, SIL OFL 1.1):**
  - **UI and prose:** `IBM Plex Sans` (`400` to `600`, sentence case, self-hosted `.woff2` under `app/web/fonts/`).
  - **Wordmark, code, and readouts:** `JetBrains Mono` (`400` to `700`, self-hosted `.ttf`, `font-variant-numeric:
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
| Primary | Solid `--cta` fill, `--cta-ink` label | At most 1 per view, pane, or dialog (`Send`, `Start job`, `Save`, `File`) |
| Secondary | `--canvas` light / `--surface` dark fill, `1px solid --line-strong`, `--shadow-sm` | Paired beside Primary (`Cancel`, `Test on 3 samples`, `Copy`) |
| Ghost | Borderless idle, `--surface` hover fill | Toolbars, widget footers (`Export`, `Save to note`), quiet dismissals |
| Danger | Ghost-danger text in menus; solid `--danger-bg` fill in confirm dialogs | Destructive actions only (solid fill reserved for final confirmation) |
| Icon Button | `28px` (`sm`) or `32px` (`md`) square, `16px` `1.5px` SVG | Widget headers, message actions, `...` overflow, pane close |

### Fixed control specs

- **Inputs and selects:** `36px` desktop height (`44px` phone, `16px` font size on phone to prevent iOS zoom), `8px`
  radius, `1px solid --line-strong`. Global `input::placeholder, textarea::placeholder` uses `--placeholder` at
  `opacity: 1` so every placeholder passes WCAG 2.2 AA (`>= 4.5:1`).
- **Alerts and notices:** Neutral `--surface` background + crisp `3px` left accent bar (`--teal`, `--petrol`, or
  `--danger`). Never apply pastel pink, peach, or amber full-box washes to alerts or warnings.
- **Segmented controls:** Recessed `--surface` track (`10px` radius, `3px` padding) with elevated `--seg-active` thumb
  (`7px` concentric radius, `--seg-shadow`).
- **Sidebar and list rows:** Borderless `32px` rows, `8px` radius, `16px` left alignment axis, strictly one active fill
  in the sidebar at a time, no redundant `Chats` row above `Recents`. Auto-collapses to a `52px` icon rail whenever the
  right Canvas pane is open on desktop; expands to `236px` when Canvas is closed or toggled via the topbar button.
- **Widget cards and page sections:** Canvas widgets use `12px` radius, `16px` padding, `12px` inner gap, pure tonal
  elevation (`#ffffff` on `#f2f4f7` light / `#1c1d21` on `#141518` dark) without wireframe borders, no `by tona` / `by
  you` author badges, no manual bottom add-widget bars, and hover-revealed icon/footer/tooltip controls.
- **Unbroken prose citations (`app/web/citations.css`):** Inside reading prose, inline document and note deep-links
  (`.doc-link-chip`, `.note-link-chip`) render as borderless Ocean Steel Blue (`#1270a8` light) / Steel Sky (`#64a8d8`
  dark) inline links with a soft `--surface` hover tint. Below the reply sits one calm, borderless `Sources` row
  (`.cite-chip`) using tonal `--surface` fills.
- **Unified pane dropzone and source chips (`app/web/dropzone.css`):** Chat, Notes, Documents, and Sources share one
  pane-scoped drop overlay (`app/web/js/drop-overlay.js`) with `dragDepth` reference counting, `12px` container radius,
  a translucent `--canvas` surface, and a `1.5px dashed --teal` border.

### Minimal 44px topbar and dedicated Search page

- **Minimal 44px topbar (zero center clutter):** Holds `[Sidebar Toggle] [tona 26px ocean-blue lockup]` on the left,
  empty breathing space in the center, and `[Canvas N]` + `...` on the right (Chat view only).
- **Dedicated Search page (`Search` in sidebar + `Ctrl K`):** Clicking `Search` (below `+ New chat`) or pressing
  `Ctrl K` opens the dedicated List-First Search sheet (`padding: 32px 40px`) with a `42px` recessed search input,
  `All | Chats | Notes | Documents | Sources` filters, and flat hairline-divided results.

### All 8 workspace screen patterns

Every screen renders inside the same Unified App Shell (`#f2f4f7` light, `#141518` dark), minimal `44px` topbar, and
flush `y = 44px` `12px`-rounded elevated sheet (`#ffffff` light, `#1c1d21` dark):

1. **Chat + Canvas:** Centered `680px` editorial reading stream with unbroken inline prose citations and hover-revealed
   actions, floating `16px` composer (`8px` concentric send button), and AI-workbench Canvas widgets. Opening Canvas
   auto-collapses the sidebar from `236px` to a `52px` icon rail.
2. **Search (List-First Skeleton):** `padding: 32px 40px` flush sheet; `Search` heading + count, `42px` recessed search
   input, borderless `All | Chats | Notes | Documents | Sources` filters, and flat hairline-divided match rows.
3. **Scheduled (List-First Skeleton):** `padding: 32px 40px` flush sheet; header (`Scheduled` + count left, Bell quiet
   hours popover + `+ New job` Primary CTA right), borderless filters, flat `1px` hairline job list with hover actions.
   Creation form and 3-sample preview open in a `460px` slide-over drawer.
4. **Notes (2-Zone Editorial Split):** `236px` subtle tonal hierarchical page tree on the left paired with a `680px`
   centered Markdown editor on the right.
5. **Documents:** Tonal left nav + flat hairline list + inspector detail inside the flush `12px` sheet. Workflows that
   replace the current list/detail (such as Reorganize) open as a full-pane inline workspace rather than stacked modals.
6. **Sources:** Tonal list + preview detail inside the flush `12px` sheet with lock cues for chat-scoped sources.
7. **Knowledge (Graph + Inspector):** Full-sheet dot-grid SVG graph canvas (Ocean-Navy and Steel-Blue concentric scopes,
   dashed superseded history arrows) with layer filters, zoom controls, and a `312px` right-hand node inspector panel.
8. **Project memory:** One flat sheet with a `920px` reading column: heading, two switches (this project, all projects), a
   hint line, hairline-divided entry rows newest first with a quiet strength label grouped as rules, decisions, facts, and dead
   ends, and a preview block. States (no project, off, empty, engine stopped or busy) use one tonal block. No badge or counter asks for attention.
9. **Settings (2-Column Layout):** Quiet `212px` left category list paired with a single `600px` max-width right column
   of flat hairline-divided rows (concentric segmented controls, toggle switches, zero nested boxes).

### Pairing matrix (Do / Don't)

| Context | Do | Don't |
|---|---|---|
| Form / dialog footer | `Secondary` + `Primary`, right-aligned | Two `Primary` buttons side-by-side |
| List / Graph default | Serene 2-column layout; open closable editorial detail pane on click | Permanent 3-column walls of stacked boxes and dropdowns |
| Quick creation | One single inline Quick-Add bar aligned with the list column | Duplicate Primary `+ New ...` sidebar button + Quick-Add bar |
| Detail metadata | One borderless inline property strip with popovers (`Due`, `List`, `Folder`) | 4-pill button strips, native `<select>` boxes, or stacked cards |
| Talk about it chat | At most ONE visible chat box (list dock auto-hides when detail opens) | Two chat inputs visible simultaneously on one screen |
| Row & section labels | Show date/context only when it adds new info beyond the group header | Repeating `Today` on every row inside the `Today` group |
| Completed checkboxes | Calm neutral `--ink-soft` fill | Bright or dark `--cta` fills competing with Primary CTAs |
| Widget header & footer | `28px` Ghost icon buttons + `...` overflow | Underlined link clusters (`Edit History Up Delete`, `SVG PNG`) |
| Alerts and notices | Neutral `--surface` + `3px` left accent bar | Full pastel pink, peach, or amber background washes |
| Full-view workflows | Full-pane inline workspace inside main sheet | Stacked modal dialogs over lists or details |
| Sidebar active state | Exactly 1 active row (`Recents` OR section nav) | Both `Chats` and a `Recents` row highlighted together |
| Idle composer | Neutral `--line-strong` border + `--compose-shadow`; blue halo only on `:focus-within` | Permanent bright accent box border while idle |
| Inline links | Underlined text inside reading prose only | Underlined text in toolbars, cards, or headers |

## 8. Motion, accessibility, and automated WCAG 2.2 AA contrast gate

- **Motion:** `100ms` to `150ms` transitions (never over `200ms`) on GPU-friendly properties (`transform`, `opacity`,
  `color`, `background-color`, `border-color`). Respect `prefers-reduced-motion`.
- **Accessibility:** Full keyboard navigation (`Ctrl K`, `:focus-visible` `2px solid var(--teal)`), ARIA landmarks,
  `>= 44px` phone touch targets, `16px` phone inputs, zero horizontal overflow.
- **Automated WCAG 2.2 AA Contrast Gate (`app/uitest/contrast.py`):** Every `ui-app` CI run executes
  `assert_wcag_contrast(page, label)` across Chat, Canvas, Notes, Documents, Sources, Scheduled, Search, and Settings in
  **both Light and Dark** modes on desktop and phone. The audit walks every visible text node, SVG `<text>`, and
  `input::placeholder` / `textarea::placeholder`, composites full alpha-blended effective backgrounds, and fails CI if
  any normal text or placeholder drops below `4.5:1` (or large text `>= 24px` / `>= 18.66px` bold drops below `3.0:1`).
- **Strict CSP (`app/web/`):** Zero inline scripts, zero inline styles, zero `innerHTML`.
- **Mandatory visual verification:** Render every UI change in Playwright Chromium across desktop (`1280x800`), canvas
  open (`1280x800`), compact (`900x720`), and phone (`400x820`) in Light and Dark, run the automated WCAG contrast
  audit, inspect every screenshot directly, and update `docs/images/tona-app-chat.png` when UI changes.
