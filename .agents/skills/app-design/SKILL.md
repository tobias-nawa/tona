---
name: app-design
description: Design, build, and visually verify UI changes for tona-app and Tona HTML mockups without AI slop. Use before creating or modifying any web UI, CSS, HTML mockup, or app design guide.
---

Read `AGENTS.md` and `docs/app/design-guide.md` completely before touching any HTML, CSS, or UI JavaScript. Never ship
or present an interface you have not rendered, clicked through, and visually inspected yourself.

## 1. Write a compact design plan first

Before editing any UI code or writing an HTML mockup, state in 5 lines:

1. **Spatial concept:** how the layout breathes (one full-height rail, no stacked global topbar + column headers,
   collapsible secondary panes instead of crushed columns).
2. **Primary focal point:** the single bold accent target (`#0f3b3e` Petrol) so two heavy dark blocks never compete.
3. **Surface hierarchy:** achromatic `#ffffff` + true neutral `#f7f7f8` / `#f3f3f5` (60%), crisp `#111214` text and
   `1px` neutral borders (30%), bold Tona brand accents `#0f3b3e` / `#0e7c7b` (10%).
4. **What is removed:** list the borders, pills, redundant labels, or telemetry lines you are stripping out.
5. **Interactive states:** default, secondary pane open, empty/loading/error, and mobile drawer (`<= 760px`).

## 2. Hard anti-AI-slop rules

Reject any draft that contains any of the following:

- Washed-out pastel tinting across neutral backgrounds, borders, or cards (such as pale teal `#eef6f6` washes
  everywhere). Neutral surfaces stay achromatic; brand color stays bold and deliberate.
- Neon mint or emerald status dots (`#34d399` / Tailwind `emerald-400`) on light surfaces, or permanent healthy-state
  dots when everything is working normally. Show status only when the engine is offline or needs user action.
- Two competing dark primary blocks stacked together (for example a dark `New chat` button directly above a dark active
  chat row).
- Global topbars filled with bordered buttons stacked on top of per-column headers.
- Decorative pills, vanity badges, marketing copy inside app chrome (such as `Local`, `Runs on this PC`, or `Private`),
  or colored status dots next to document titles.
- Emojis used as UI icons (always use crisp `1.5px` monoline SVGs), purple gradients, glassmorphism, or cards nested
  inside cards.
- Absolutely positioned `Copy` buttons overlapping `<pre>` code lines on narrow viewports.
- Sluggish animations (`> 200ms`) or layout-triggering transitions (`width`, `height`, `top`, `left`); keep transitions
  in `100ms` to `150ms` on `transform`, `opacity`, `color`, `background-color`, and `border-color`.
- Inline scripts, inline styles, or `innerHTML` in production `app/web/` (strict CSP).

## 3. Mandatory visual verification loop (Observe -> Critique -> Iterate)

Never present an HTML mockup, CSS change, or UI PR without running this loop first:

1. **Render in a real browser** (Playwright `app/uitest/` or headless `chromium-browser --headless=new --screenshot=...`)
   across at least **four views**:
   - Desktop default (`1280x800`)
   - Desktop with secondary pane or canvas open (`1280x800`)
   - Compact desktop (`900x720`)
   - Phone (`400x820`)
2. **Click through real interactions** (tabs, canvas toggle, mobile drawer, keyboard shortcuts) and confirm zero console
   errors and zero CSP violations.
3. **Open and inspect every screenshot yourself** (`read_file`) against this 7-point rubric:
   - **No clipping or overflow:** zero horizontal scroll, no crushed reading column, no hidden composer below the fold,
     no overlapping `Copy` buttons or controls.
   - **No responsive leaks:** mobile-only controls (hamburger menu) stay hidden on desktop; desktop rail collapses
     cleanly on phone (`<= 760px`).
   - **Single clear focal point:** eye lands naturally on the logo and primary action; no competing dark blocks.
   - **Zero AI slop:** no pale pastel washes, no button chrome clutter, no decorative pills or emojis.
   - **Optical alignment and rhythm:** consistent 4px/8px spacing, crisp baseline alignment, clean `tabular-nums`.
   - **Worst-case data check:** long titles truncate with ellipsis, long code lines scroll inside `<pre>` without
     breaking layout, empty and error states look intentional.
   - **Contrast and accessibility:** WCAG 2.2 AA+ text contrast, clear `:focus-visible` ring (`#0e7c7b`), `>= 44px`
     phone touch targets, `16px` mobile inputs.
4. **Fix every defect and re-screenshot.** Repeat until all 4 screenshots pass cleanly (stop after 3 rounds and ask the
   user if a product trade-off needs a decision).
5. **Keep docs and screenshots current:** any visual change to `app/web/` updates `docs/app/design-guide.md` and
   `docs/images/tona-app-chat.png` in the same pull request.

## Maintenance

- Commits end with `Assisted-by: <agent>:<model>` and nothing else about the tool.
- This file is generated from `tools/agent_files/app-design.md` by `tools/gates/agent_files.py`; edit the template, not
  the copies.
