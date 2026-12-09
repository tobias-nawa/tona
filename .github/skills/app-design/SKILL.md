---
name: app-design
description: Design, build, and visually verify UI changes for tona-app and Tona HTML mockups without AI slop. Use before creating or modifying any web UI, CSS, HTML mockup, or app design guide.
---

Read `AGENTS.md` and `docs/app/design-guide.md` completely before touching any HTML, CSS, or UI JavaScript. Never ship
or present an interface you have not rendered, contrast-audited, clicked through, and visually inspected yourself.

## 1. Write a compact design plan first

Before editing any UI code or writing an HTML mockup, state in 5 lines:

1. **Spatial architecture:** Unified App Shell (`#f2f4f7` light, `#141518` Nordic Matte Graphite dark) with one `44px`
   Global Command Topbar and flush `y = 44px` `12px`-rounded elevated sheets (`#ffffff` light, `#1c1d21` dark, `0px`
   vertical step). Sidebar auto-collapses from `236px` to a `52px` icon rail whenever the right Canvas pane opens.
2. **Primary focal point:** Ocean Navy (`#102a43` light, `#1d557a` dark) owns at most one Primary CTA per view, pane,
   or dialog. Only one sidebar row carries an active fill at a time. Interactive accents use Ocean Steel Blue (`#1270a8`
   light) and desaturated Steel Sky (`#64a8d8` dark). In dark mode, keep `+`, checkmarks, badge counts, and Calculator
   `=` in calm neutral ink (`#b8c0cc`); reserve `#38bdf8` exclusively for the Tuna brand mark (never UI chrome).
3. **Surface and color hierarchy:** Surfaces over borders (60% tonal neutral shell + sheets, 30% high-contrast ink and
   sparing hairlines, 10% Ocean-Navy / Steel-Blue brand accents). Style alerts with a neutral `--surface` fill plus a
   crisp `3px` left accent bar (zero pastel pink or amber washes).
4. **What is removed:** list the wireframe borders, underlined action links, redundant column headers, author badges,
   stacked modals, or nested cards you are stripping out.
5. **Interactive states:** default chat (`236px` rail), Canvas open (`52px` icon rail), workspace views (`Scheduled`,
   `Documents`, `Notes`, `Sources`), empty/error states, and phone (`<= 760px`), in both Light and Dark.

## 2. Core v2.2 craft rules

### Shell, alignment axes (Fluchtlinien), and brand lockup

- **Strict 4px / 8px spatial grid:** Use `4, 8, 12, 16, 20, 24, 32, 48px` tokens. Avoid arbitrary pixel values (`7px`,
  `11px`, `13px`, `18px`). Follow Gestalt Proximity (`Inner <= Outer`, e.g., `16px` card padding >= `12px` inner gap).
- **Minimal 44px topbar and dedicated Search page:** The `44px` topbar holds ONLY `[Sidebar toggle] [tona lockup]` left,
  empty breathing space in the center (no global search bar), and borderless `[Canvas N]` + `...` right (Chat view
  only). Search lives as a dedicated `Search` item (`Ctrl K`) directly below `+ New chat`, opening a dedicated
  List-First Search page (`42px` recessed input, category filters, flat hairline results). Do not place a second logo
  header in the rail or a duplicate `Canvas N widgets x` bar inside the desktop Canvas pane (keep a Sheet close header
  on phone `<= 760px`).
- **Locked axes:** Chat sheet top edge and top Canvas widget top edge lock to `y = 44px` (`0px` step). Reading prose
  (`680px`) aligns pixel-for-pixel with the composer textarea left edge. List-First pages (`padding: 32px 40px`) lock
  title, filter pills, and list rows onto one `40px` left axis, and header CTA + row status onto one `40px` right axis.
- **Unified Ocean-Blue App-Icon Tuna lockup:** Use identical fish colors in BOTH Light and Dark (`#38bdf8` dorsal,
  `#22a6b3` mid, `#177b88` fin, `#f4fbff` light / `#eef8fb` dark belly, `#0c1829` eye) wrapped in `<g class="tuna-fish">`
  with subtle app-icon drop-shadow inside `viewBox="8 14 256 68"` (`overflow: visible`; `26px` topbar, `32px` sign-in),
  paired with `#102a43` light / `#f1f5f9` dark wordmark.

### Typography, shape, and component primitives

- **Typefaces (self-hosted, SIL OFL 1.1):** `IBM Plex Sans` (`400` to `600`, sentence case) for all UI and prose;
  `JetBrains Mono` (`tabular-nums`) strictly for the `tona` wordmark, code, formulas, numeric readouts, paths,
  filenames, and `Ctrl K`. Keep metadata captions in `IBM Plex Sans`.
- **Shape Language Matrix and concentric radii (`R_inner = R_outer - Padding`):**
  - `0px` sharp structural rows and hairline splits; `4px` micro caps/inline code/checkboxes; `8px` controls (buttons,
    inputs, nav rows, concentric `16 - 8 = 8px` composer send button); `12px` elevated sheets, Canvas widget cards,
    popovers, dialogs; `16px` floating composer and user message bubbles; `9999px` sparingly for compact metadata chips.
  - Segmented controls use a `10px` track, `3px` padding, and `7px` concentric active thumb.
- **Strict button system (4 variants + Icon Button, sizes `28px` / `32px` / `36px`, `>= 44px` phone, `8px` radius):**
  `Primary` (max 1 per view/dialog, `--cta`), `Secondary` (paired with Primary), `Ghost` (toolbars, hover actions),
  `Danger` (ghost-danger in menus, solid `--danger-bg` only in destructive confirm dialogs), and `Icon Button` (`16px`
  `1.5px` monoline SVG). Inputs and selects use `36px` desktop height (`16px` font on phone) to match `lg` buttons.
- **Full-pane inline workspaces over stacked modals:** When a workflow replaces the current list or detail view (such as
  Reorganize, Plan my day, or Search), render a full-pane inline workspace inside the main sheet instead of stacking
  modals. Use slide-over drawers (`460px`) for creation forms and dialogs only for focused confirmations.
- **Serene 2-column defaults and open editorial details:** List-first and graph views (`Todos`, `Knowledge`) default to
  a calm 2-column layout and open a closable right-hand editorial detail/inspector pane on click (never permanent
  3-column walls of widgets). Inside detail panes, use ONE borderless inline property strip with popovers (never
  4-button pill groups or native `<select>` boxes), at most ONE quiet tonal context block (`Source`, `Summary`), and
  borderless inline inputs.
- **One entry point, one chat box, zero redundant labels:** Never duplicate a Primary `+ New ...` sidebar button above
  an inline Quick-Add bar, never repeat a group heading on every row below it (no `Today` label under `Today`), never
  split a unified list into redundant sidebar source silos, and render completed checkboxes in neutral `--ink-soft`
  (never dark `--cta`). A list/graph bottom "Talk about it" composer must auto-hide whenever a detail/inspector pane or
  full-pane planner opens so **never more than one chat box is visible at once**.
- **AI-workbench Canvas and progressive disclosure:** Canvas holds AI output widgets without `by tona` / `by you`
  labels and without manual bottom `+ Add widget` / `+ Calculator` / `+ Clock` button bars (place manual additions in
  the topbar `...` menu). Keep message actions, widget header/footer controls, Calculator `Copy`, and chart hover
  tooltips/readouts at `opacity: 0` when idle on desktop, revealing smoothly (`120ms`) on hover or focus.
- **Unbroken prose citations:** Render inline citations as borderless Steel-Blue text links with quiet superscript
  indices, followed by one calm borderless `Sources` row below the reply. Never punch holes in paragraphs with pills.

## 3. Hard anti-AI-slop rules

Reject any draft that contains any of the following:

- Wireframe `1px` borders around every surface (use tonal shell/sheet contrast and whisper-soft shadows instead).
- Underlined link clusters (`Edit History Up Delete`, `SVG PNG Insert into note`) or exposed `Rename` / `Delete` text
  in headers. Reserve underlined links strictly for hyperlinks inside prose.
- Pastel pink or amber washes on alert/notice boxes (use neutral `--surface` + crisp `3px` left accent bar), washed-out
  pastel neutral backgrounds, orange/amber/yellow chrome near the Tuna mark, neon emerald status dots on light surfaces,
  or permanent healthy-state indicators (show engine status only when offline or requiring user action).
- Stacked modals where a full-pane inline workspace fits, two competing Primary dark blocks, two simultaneous chat boxes
  on screen, a Primary `+ New` button duplicated next to an inline Quick-Add bar, stacked mini-cards or native
  `<select>` dropdowns inside editorial detail panes, redundant row labels repeating their section header, two
  simultaneous active sidebar rows, a redundant `Chats` nav item above `Recents`, decorative badges (`Local`, `Private`,
  `Runs on this PC`), emoji UI icons, glassmorphism, or card-in-card nesting.
- Absolutely positioned `Copy` buttons overlapping `<pre>` code lines, animations over `200ms`, or layout-triggering
  transitions. Keep transitions in `100ms` to `150ms` on `transform`, `opacity`, `color`, `background-color`, and
  `border-color`.
- Inline scripts, inline styles, or `innerHTML` in production `app/web/` (strict CSP).

## 4. Mandatory visual and WCAG 2.2 AA verification loop

Never present an HTML mockup, CSS change, or UI PR without running this loop first:

1. **Render in a real browser** (Playwright `app/uitest/` or headless Chromium) across at least **four views** in both
   Light and Dark:
   - Desktop default (`1280x800`, Canvas closed, `236px` rail)
   - Desktop with Canvas open (`1280x800`, `52px` icon rail, Light and Dark)
   - Workspace view (`1280x800`, e.g. `Scheduled` or `Documents`)
   - Phone (`400x820`, collapsed drawer, full-bleed reading sheet)
2. **Run automated WCAG 2.2 AA contrast verification (mandatory in Light and Dark):** Run `assert_wcag_contrast`
   (`app/uitest/contrast.py`, enforced automatically by CI `ui-app`) or the equivalent DOM contrast audit for mockups.
   Every visible text element, SVG `<text>`, and `input::placeholder` / `textarea::placeholder` must meet `>= 4.5:1`
   against its full alpha-composited effective background (`>= 3.0:1` for large text `>= 24px` or `>= 18.66px` bold).
   Never weaken contrast tokens or rely on unverified `opacity < 1` on text.
3. **Click through real interactions** (Canvas toggle, rail toggle, popovers, filters, drawers, mobile drawer, keyboard
   shortcuts) and confirm zero console errors, zero CSP violations, and zero horizontal overflow.
4. **Open and inspect every screenshot yourself** (`read_file`) against this 7-point rubric:
   - **Alignment axes (Fluchtlinien):** verify `y = 44px` flush top alignment between Chat sheet and top Canvas widget,
     and exact left/right alignment on List-First pages.
   - **No clipping or overflow:** zero horizontal scroll, unobstructed charts at rest, no clipped action rows or hidden
     composer below the fold, no clipped drop-shadows on `.brand-logo`.
   - **No responsive leaks:** mobile-only controls stay hidden on desktop; phone Canvas sheet shows its close header.
   - **Single clear focal point:** one Primary CTA per view, one active sidebar row, no wireframe clutter.
   - **Zero AI slop:** no pastel alert washes, no boxed pills in prose, no stacked modals, no card-in-card nesting.
   - **Worst-case data check:** long titles truncate with ellipsis, long code lines scroll inside `<pre>`, empty states
     look intentional.
   - **Contrast and accessibility:** automated WCAG 2.2 AA audit passes (`>= 4.5:1` including placeholders in Light and
     Dark), clear `:focus-visible` ring (`--teal`), `>= 44px` phone touch targets, `16px` mobile inputs.
5. **Fix every defect and re-screenshot.** Repeat until all views pass cleanly (stop after 3 rounds and ask the user if
   a product trade-off needs a decision).
6. **Keep docs and screenshots current:** any visual change to `app/web/` updates `docs/app/design-guide.md` and
   `docs/images/tona-app-chat.png` in the same pull request.

## Maintenance

- Commits end with `Assisted-by: <agent>:<model>` and nothing else about the tool.
- This file is generated from `tools/agent_files/app-design.md` by `tools/gates/agent_files.py`; edit the template, not
  the copies.
