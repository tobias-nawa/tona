# Brand assets

Use these files unmodified when writing about or linking to Tona.

## Files

| File | Format | Use |
|---|---|---|
| [tona-mark.svg](tona-mark.svg) | SVG (`50x50`) | Default light app icon (Nordic Mist tile + drop shadow), favicon |
| [tona-mark-dark.svg](tona-mark-dark.svg) | SVG (`50x50`) | Dark companion app icon (Deep Navy tile + halo/depth) for macOS dark mode |
| [tona-icon-256.png](tona-icon-256.png) | PNG (`256x256`) | Default light raster app icon generated from `tona-mark.svg` (`tools/gen_app_icons.py`) |
| [tona-icon-dark-256.png](tona-icon-dark-256.png) | PNG (`256x256`) | Dark companion raster app icon generated from `tona-mark-dark.svg` (`tools/gen_app_icons.py`) |
| [tona-logo-dark.svg](tona-logo-dark.svg) | SVG (`320x96`) | Horizontal lockup on dark backgrounds |
| [tona-logo-light.svg](tona-logo-light.svg) | SVG (`320x96`) | Horizontal lockup on light backgrounds |
| [tona-social-preview.png](tona-social-preview.png) | PNG (`1280x640`) | GitHub social preview and link cards |

## Colors

The Tuna pixel mark uses the same ocean-blue app-icon palette in both Light and Dark themes so brand identity never shifts with color scheme.

| Name | Hex | Role |
|---|---|---|
| Tuna Dorsal | `#38bdf8` | Upper body pixels of the Tuna mark (Light and Dark; brand mark only, never UI chrome) |
| Tuna Mid | `#22a6b3` | Mid-body pixels of the Tuna mark (Light and Dark) |
| Tuna Fin | `#177b88` | Pectoral fin pixels of the Tuna mark (Light and Dark) |
| Tuna Belly | `#f4fbff` (light) / `#eef8fb` (dark) | Lower body pixels of the Tuna mark with subtle depth shadow |
| Tuna Eye | `#0c1829` | Eye pixel of the Tuna mark (Light and Dark) |
| Ocean Navy | `#102a43` (light) / `#1d557a` (dark) | Primary CTA fill and light-mode wordmark (`#f1f5f9` wordmark in dark mode) |
| Ocean Steel Blue | `#1270a8` (light) / `#64a8d8` (dark) | Interactive accent: inline links, focus rings, and chart series 0 |
| Nordic Mist | `#f8fcff` -> `#e3eff8` | Default light app icon tile gradient (inner rim `#cde0ed`, fish dorsal `#1278b8`) |
| Deep Navy | `#1c3356` -> `#0e1c33` | Dark companion app icon tile gradient (inner rim `#2b4975`, fish dorsal `#38bdf8`) |

In the `tona-app` topbar and sign-in view, the inline SVG lockup uses `viewBox="8 14 256 68"` with `overflow: visible`, wraps the fish layers in `<g class="tuna-fish">` for its subtle app-icon drop-shadow, and renders at `26px` height in the `44px` topbar (`32px` on sign-in).

Do not use orange, amber, or yellow with the Tona mark. Full UI color tokens: [docs/app/design-guide.md](../app/design-guide.md).

## Fonts

- UI and prose: `IBM Plex Sans` (SIL OFL 1.1)
- Wordmark and technical readouts: `JetBrains Mono` (SIL OFL 1.1)

## Terminal mark

The tuna mark uses a `20x10` pixel grid. In a terminal, two pixel rows pack into one Unicode half-block line:

```text
 ▄      ▄██
  ▀█▄ █▄██████▄▄
    ██████████████▄
  ▄█▀ ▀███████████▀▀
 ▀       ▀█ ▀▀▀▀
```

## Screenshots

- Control center: [tona-start.png](../images/tona-start.png)
- Browser chat and notes (`tona app`): [tona-app-chat.png](../images/tona-app-chat.png)
