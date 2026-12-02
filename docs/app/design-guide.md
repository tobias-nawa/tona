# Tona App Design Guide

Visual rules for `tona-app` (`app/web/`): a calm, single-theme light workspace grounded in deep Petrol `#0f3b3e`,
crisp white, `Schibsted Grotesk`, and `JetBrains Mono`.

## Core principles

1. **Floating white sheet in a Petrol frame.** On desktop (`>= 1024px`), a `#ffffff` main sheet (`12px` radius, subtle
   shadow) sits inside a deep Petrol `#0f3b3e` sidebar frame.
2. **No orange, amber, or yellow.** Never use `#e9a23b` or warm amber tones. Focus rings use Signal Teal `#0e7c7b`
   with a soft teal halo (`rgba(14, 124, 123, 0.14)`). Local status indicators use `#0e7c58` (or `#34d399` on Petrol).
3. **No pastel pill soup or vanity KPI cards.** Keep surfaces crisp (`#ffffff`, `#f7f9f9`, `#eff3f3`) with hairline
   dividers (`rgba(15, 59, 62, 0.10)`). Show status with a quiet dot and sentence-case text.
4. **Chat-first workspace.** Centered reading flow, deep Petrol `#0f3b3e` user bubbles with white text, structured
   answers, and a floating bottom composer dock.
5. **No AI tropes.** No sparkles, purple gradients, frosted-glass cards, or emoji as UI icons.
6. **Tabular numerals.** Apply `font-variant-numeric: tabular-nums` to counts, dates, versions, sizes, and rates.
7. **Strict CSP.** Keep `app/web/` free of inline scripts, inline styles, and `innerHTML`.

## Color tokens (WCAG 2.2 AA+)

| Token | Value | Role |
|---|---|---|
| `--petrol` | `#0f3b3e` | Desktop sidebar shell, primary actions, user message bubbles |
| `--petrol-dark` | `#0a2a2d` | Primary action hover |
| `--teal` | `#0e7c7b` | Focus rings, notices, interactive accents, search highlights |
| `--canvas` | `#ffffff` | Floating main workspace sheet |
| `--surface` | `#f7f9f9` | Subtle fills, code blocks, secondary controls |
| `--hover` | `#eff3f3` | Quiet list and row hover |
| `--ink` | `#0f1718` | Primary headings and body text |
| `--ink-soft` | `#4b5a5c` | Secondary copy, assistant prose, detail notes |
| `--muted` | `#5a6a6c` | Metadata, timestamps, labels |
| `--line` | `rgba(15, 59, 62, 0.10)` | Hairline dividers and card edges |
| `--line-strong` | `rgba(15, 59, 62, 0.18)` | Composer and input borders |
| `--ok` | `#0e7c58` | Live local indicator and verified state |
| `--danger` | `#c42b23` | Destructive actions and errors |

## Typography

- **UI and prose:** `Schibsted Grotesk` (`400`–`700`, tight `-0.02em` heading tracking, sentence case).
- **Technical readouts:** `JetBrains Mono` with `tabular-nums` for shortcuts, logs, paths, and rates.

## Layout and responsive rules

- **Desktop (`>= 1024px`):** `244px` Petrol sidebar + floating white main sheet (`12px` radius). Notes splits into
  page content and right-hand assistant pane; Chat pairs with the Canvas pane.
- **Phone (`360px`–`430px`):** Full-bleed white canvas, single-column views, `>= 44px` touch targets, `16px` inputs
  (no iOS zoom), safe-area insets, bottom tab bar, zero horizontal scroll.
