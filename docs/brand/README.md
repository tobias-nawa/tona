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

| Name | Hex | Role |
|---|---|---|
| Nordic Mist | `#f8fcff` -> `#e3eff8` | Default light app icon tile gradient (inner rim `#cde0ed`, fish dorsal `#1278b8`) |
| Deep Navy | `#1c3356` -> `#0e1c33` | Dark companion app icon tile gradient (inner rim `#2b4975`, fish dorsal `#38bdf8`) |
| Deep Petrol | `#0b353a` | Primary CTA, light-mode wordmark and tuna dorsal |
| Ocean Teal | `#0b7a80` | Focus rings, light-mode mid-body, active cues (`#2c7b82` belly for 4.5:1 contrast) |
| Sea-Glass Teal | `#5fa8ad` | Nordic Matte Graphite dark-mode accent and tuna dorsal (`#33747a` belly, `#a7d1d4` fin) |
| Mint | `#34d399` | Live local indicator, dark-mode cursor |

In the `tona-app` topbar and sign-in view, the inline SVG lockup uses a tight-cropped `viewBox="8 16 254 64"` rendered at `26px` height in the `44px` topbar (`30px` on sign-in) so the tuna mark stays crisp and aligned on the left rail axis.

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
