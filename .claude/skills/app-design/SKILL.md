---
name: app-design
description: Design, build, and visually verify UI changes for tona-app and Tona HTML mockups without AI slop. Use before creating or modifying any web UI, CSS, HTML mockup, or app design guide.
---

Read `AGENTS.md` and `docs/app/design-guide.md` completely before touching any HTML, CSS, or UI JavaScript. Never ship
or present an interface you have not rendered, clicked through, and visually inspected yourself.

## 1. Write a compact design plan first

Before editing any UI code or writing an HTML mockup, state in 5 lines:

1. **Spatial architecture:** Unified App Shell (`#f2f4f7` light, `#141518` Nordic Matte Graphite dark) with one `44px`
   Global Command Topbar and flush `y = 44px` `12px`-rounded elevated sheets (`#ffffff` light, `#1c1d21` dark, `0px`
   vertical step). Sidebar auto-collapses from `236px` to a `52px` icon rail whenever the right Canvas pane opens.
2. **Primary focal point:** Deep Petrol (`#0b353a` light, `#1f6266` dark) owns at most one Primary CTA per view, pane,
   or dialog. Only one sidebar row carries an active fill at a time. In dark mode, keep `+`, checkmarks, badge counts,
   and Calculator `=` in calm neutral ink (`#b4bac6`); reserve Sea-Glass Teal (`#5fa8ad`) strictly for clickable inline
   links, focus rings, and chart series 0 (zero electric neon `#38bdf8`).
3. **Surface and color hierarchy:** Surfaces over borders (60% tonal neutral shell + sheets, 30% high-contrast ink and
   sparing hairlines, 10% Petrol/Ocean Teal brand accents) following the Radix 12-step functional scale verified for
   WCAG 2.2 AA+ and APCA Lc targets.
4. **What is removed:** list the wireframe borders, underlined action links, redundant column headers, author badges,
   or nested cards you are stripping out.
5. **Interactive states:** default chat (`236px` rail), Canvas open (`52px` icon rail), List-First workspace views
   (`Scheduled`, `Documents`, `Notes`, `Sources` with creation drawer), empty/error states, and phone (`<= 760px`).

## 2. Core v2.1 craft rules

### Shell, alignment axes (Fluchtlinien), and grid

- **Strict 4px / 8px spatial grid:** Use `4, 8, 12, 16, 20, 24, 32, 48px` tokens. Avoid arbitrary pixel values (`7px`,
  `11px`, `13px`, `18px`). Follow Gestalt Proximity (`Inner <= Outer`, e.g., `16px` card padding >= `12px` inner gap).
- **Minimal 44px topbar and dedicated Search page:** The `44px` topbar holds ONLY `[Sidebar toggle] [tona lockup]` left,
  empty breathing space in the center (no global search bar), and borderless `[Canvas N]` + `...` right (Chat view
  only). Search lives as a dedicated `Search` item (`Ctrl K`, magnifying glass icon in both `236px` rail and `52px`
  icon rail) directly below `+ New chat`, opening a dedicated List-First Search page (`42px` recessed input, category
  filters, flat hairline results). Do not place a second logo header in the rail or a duplicate `Canvas N widgets x`
  bar inside the desktop Canvas pane (keep a Sheet close header on phone `<= 760px`).
- **Locked axes:** Chat sheet top edge and top Canvas widget top edge lock to `y = 44px` (`0px` step). Reading prose
  (`680px`) aligns pixel-for-pixel with the composer textarea left edge. List-First pages (`padding: 32px 40px`) lock
  title, filter pills, and list rows onto one `40px` left axis, and header CTA + row status onto one `40px` right axis.
- **Brand lockup:** Use tight-cropped `viewBox="8 16 254 64"` (`25px` in topbar, `30px` expanded, `32px` sign-in) with
  enriched light fills (`#0b3438` Petrol, `#0a6f75` dorsal, `#2c7b82` belly) and Nordic Matte Graphite dark fills
  (`#5fa8ad` dorsal, `#33747a` mid, `#a7d1d4` belly, `#8de2c8` eye, `#e5e7eb` wordmark).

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
  `Primary` (max 1 per view/dialog), `Secondary` (paired with Primary), `Ghost` (toolbars, hover actions), `Danger`
  (ghost-danger in menus, solid fill only in destructive confirm dialogs), and `Icon Button` (`16px` `1.5px` monoline
  SVG). Inputs and selects use `36px` desktop height (`16px` font on phone) to match `lg` buttons on one baseline.
- **List-First workspace pages:** `Scheduled`, `Documents`, `Notes`, and `Sources` open to a flat hairline-divided list
  with at most 2 header controls (quiet utility icon popover + one `+ New ...` Primary CTA). Open creation forms and
  multi-step previews in a focused slide-over drawer or dialog, never permanently splayed across the page.
- **AI-workbench Canvas and progressive disclosure:** Canvas holds AI output widgets without `by tona` / `by you`
  labels and without manual bottom `+ Add widget` / `+ Calculator` / `+ Clock` button bars (place manual additions in
  the topbar `...` menu). Keep message actions, widget header/footer controls, Calculator `Copy`, and chart hover
  tooltips/readouts at `opacity: 0` when idle on desktop, revealing smoothly (`120ms`) on hover or focus.
- **Unbroken prose citations:** Render inline citations as borderless colored text links with quiet superscript indices,
  followed by one calm borderless `Sources` row below the reply. Never punch holes in paragraphs with boxed pills.

## 3. Hard anti-AI-slop rules

Reject any draft that contains any of the following:

- Wireframe `1px` borders around every surface (use tonal shell/sheet contrast and whisper-soft shadows instead).
- Underlined link clusters (`Edit History Up Delete`, `SVG PNG Insert into note`) or exposed `Rename` / `Delete` text
  in headers. Reserve underlined links strictly for hyperlinks inside prose.
- Washed-out pastel tinting across neutral backgrounds, orange/amber/yellow chrome near the Tuna mark, neon emerald
  status dots (`#34d399`) on light surfaces, or permanent healthy-state indicators (show engine status only when offline
  or requiring user action).
- Two competing Primary dark blocks, two simultaneous active sidebar rows, a redundant `Chats` nav item above `Recents`,
  decorative badges (`Local`, `Private`, `Runs on this PC`), emoji UI icons, glassmorphism, or card-in-card nesting.
- Absolutely positioned `Copy` buttons overlapping `<pre>` code lines, animations over `200ms`, or layout-triggering
  transitions. Keep transitions in `100ms` to `150ms` on `transform`, `opacity`, `color`, `background-color`, and
  `border-color`.
- Inline scripts, inline styles, or `innerHTML` in production `app/web/` (strict CSP).

## 4. Mandatory visual verification loop (Observe -> Critique -> Iterate)

Never present an HTML mockup, CSS change, or UI PR without running this loop first:

1. **Render in a real browser** (Playwright `app/uitest/` or headless Chromium) across at least **four views**:
   - Desktop default (`1280x800`, Canvas closed, `236px` rail)
   - Desktop with Canvas open (`1280x800`, `52px` icon rail, light and dark)
   - List-First workspace view (`1280x800`, e.g. `Scheduled`)
   - Phone (`400x820`, collapsed drawer, full-bleed reading sheet)
2. **Click through real interactions** (Canvas toggle, rail toggle, popovers, filters, creation drawer, mobile drawer,
   keyboard shortcuts) and confirm zero console errors, zero CSP violations, and zero horizontal overflow.
3. **Open and inspect every screenshot yourself** (`read_file`) against this 7-point rubric:
   - **Alignment axes (Fluchtlinien):** verify `y = 44px` flush top alignment between Chat sheet and top Canvas widget,
     and exact left/right alignment on List-First pages.
   - **No clipping or overflow:** zero horizontal scroll, unobstructed charts at rest, no clipped action rows or hidden
     composer below the fold.
   - **No responsive leaks:** mobile-only controls stay hidden on desktop; phone Canvas sheet shows its close header.
   - **Single clear focal point:** one Primary CTA per view, one active sidebar row, no wireframe clutter.
   - **Zero AI slop:** no boxed pills in prose, no underlined link bars, no card-in-card nesting, no decorative badges.
   - **Worst-case data check:** long titles truncate with ellipsis, long code lines scroll inside `<pre>`, empty states
     look intentional.
   - **Contrast and accessibility:** WCAG 2.2 AA+ and APCA Lc targets, clear `:focus-visible` ring (`--teal`),
     `>= 44px` phone touch targets, `16px` mobile inputs.
4. **Fix every defect and re-screenshot.** Repeat until all views pass cleanly (stop after 3 rounds and ask the user if
   a product trade-off needs a decision).
5. **Keep docs and screenshots current:** any visual change to `app/web/` updates `docs/app/design-guide.md` and
   `docs/images/tona-app-chat.png` in the same pull request.

## Maintenance

- Commits end with `Assisted-by: <agent>:<model>` and nothing else about the tool.
- This file is generated from `tools/agent_files/app-design.md` by `tools/gates/agent_files.py`; edit the template, not
  the copies.
