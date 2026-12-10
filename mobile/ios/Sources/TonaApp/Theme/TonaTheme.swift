// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI

public struct TonaPalette {
    public let shell: Color
    public let sheet: Color
    public let subpane: Color
    public let surface: Color
    public let hover: Color
    public let activeSoft: Color
    public let line: Color
    public let lineSubtle: Color
    public let lineStrong: Color

    public let ink: Color
    public let inkBody: Color
    public let inkSoft: Color
    public let muted: Color
    public let faint: Color

    public let cta: Color
    public let ctaHover: Color
    public let ctaInk: Color
    public let accent: Color
    public let danger: Color
    public let dangerBg: Color
    public let success: Color
    public let neutralCue: Color
    public let chart0: Color
    public let chart1: Color

    // Canonical Ocean-Blue Tuna pixels: identical ocean-blue hue in Light and Dark.
    public static let tunaTop = Color(hex: 0x38BDF8)
    public static let tunaMid = Color(hex: 0x22A6B3)
    public static let tunaFin = Color(hex: 0x177B88)
    public static let tunaBelly = Color(hex: 0xF4FBFF)
    public static let tunaEye = Color(hex: 0x0C1829)

    public static let light = TonaPalette(
        shell: Color(hex: 0xF2F4F7),
        sheet: Color(hex: 0xFFFFFF),
        subpane: Color(hex: 0xF8F9FB),
        surface: Color(hex: 0xEEF1F5),
        hover: Color(hex: 0xE6EBF2),
        activeSoft: Color(hex: 0xEEF4FA),
        line: Color(hex: 0xE4E8EF),
        lineSubtle: Color(hex: 0xEDF0F5),
        lineStrong: Color(hex: 0xC8D1DD),
        ink: Color(hex: 0x0F1722),
        inkBody: Color(hex: 0x1B2431),
        inkSoft: Color(hex: 0x394656),
        muted: Color(hex: 0x505D6D),
        faint: Color(hex: 0x546171),
        cta: Color(hex: 0x102A43),
        ctaHover: Color(hex: 0x183B5C),
        ctaInk: Color(hex: 0xFFFFFF),
        accent: Color(hex: 0x1270A8),
        danger: Color(hex: 0xB4231E),
        dangerBg: Color(hex: 0xB4231E),
        success: Color(hex: 0x1A6B42),
        neutralCue: Color(hex: 0x505D6D),
        chart0: Color(hex: 0x102A43),
        chart1: Color(hex: 0x1270A8)
    )

    public static let dark = TonaPalette(
        shell: Color(hex: 0x141518),
        sheet: Color(hex: 0x1C1D21),
        subpane: Color(hex: 0x18191D),
        surface: Color(hex: 0x25272D),
        hover: Color(hex: 0x2C2F37),
        activeSoft: Color(hex: 0x222C38),
        line: Color(hex: 0x2A2D35),
        lineSubtle: Color(hex: 0x24262E),
        lineStrong: Color(hex: 0x3B404C),
        ink: Color(hex: 0xE5E8EE),
        inkBody: Color(hex: 0xD6DBE3),
        inkSoft: Color(hex: 0xC4CBD6),
        muted: Color(hex: 0xA1ABB9),
        faint: Color(hex: 0x95A0B0),
        cta: Color(hex: 0x1D557A),
        ctaHover: Color(hex: 0x256894),
        ctaInk: Color(hex: 0xF3F7FA),
        accent: Color(hex: 0x64A8D8),
        danger: Color(hex: 0xEB7A75),
        dangerBg: Color(hex: 0xA83C36),
        success: Color(hex: 0x63B389),
        neutralCue: Color(hex: 0xB8C0CC),
        chart0: Color(hex: 0x64A8D8),
        chart1: Color(hex: 0x8D98AA)
    )

    public static func forScheme(_ scheme: ColorScheme) -> TonaPalette {
        scheme == .dark ? .dark : .light
    }
}

public enum TonaRadius {
    public static let xs: CGFloat = 4
    public static let sm: CGFloat = 8
    public static let md: CGFloat = 12
    public static let lg: CGFloat = 16
}

public enum TonaSpacing {
    public static let xs: CGFloat = 4
    public static let sm: CGFloat = 8
    public static let md: CGFloat = 12
    public static let lg: CGFloat = 16
    public static let xl: CGFloat = 24
}

/// Dynamic Type semantic typography helpers backed by iOS text styles.
public enum TonaFont {
    public static func largeTitle(weight: Font.Weight = .semibold, design: Font.Design = .default) -> Font {
        .system(.largeTitle, design: design).weight(weight)
    }

    public static func title(weight: Font.Weight = .semibold, design: Font.Design = .default) -> Font {
        .system(.title, design: design).weight(weight)
    }

    public static func title2(weight: Font.Weight = .semibold, design: Font.Design = .default) -> Font {
        .system(.title2, design: design).weight(weight)
    }

    public static func title3(weight: Font.Weight = .semibold, design: Font.Design = .default) -> Font {
        .system(.title3, design: design).weight(weight)
    }

    public static func headline(weight: Font.Weight = .semibold, design: Font.Design = .default) -> Font {
        .system(.headline, design: design).weight(weight)
    }

    public static func body(weight: Font.Weight = .regular, design: Font.Design = .default) -> Font {
        .system(.body, design: design).weight(weight)
    }

    public static func callout(weight: Font.Weight = .regular, design: Font.Design = .default) -> Font {
        .system(.callout, design: design).weight(weight)
    }

    public static func subheadline(weight: Font.Weight = .regular, design: Font.Design = .default) -> Font {
        .system(.subheadline, design: design).weight(weight)
    }

    public static func footnote(weight: Font.Weight = .regular, design: Font.Design = .default) -> Font {
        .system(.footnote, design: design).weight(weight)
    }

    public static func caption(weight: Font.Weight = .regular, design: Font.Design = .default) -> Font {
        .system(.caption, design: design).weight(weight)
    }

    public static func caption2(weight: Font.Weight = .regular, design: Font.Design = .default) -> Font {
        .system(.caption2, design: design).weight(weight)
    }

    public static func mono(_ style: Font.TextStyle = .footnote, weight: Font.Weight = .regular) -> Font {
        .system(style, design: .monospaced).weight(weight)
    }
}

public extension Color {
    init(hex: UInt32, alpha: Double = 1.0) {
        let r = Double((hex >> 16) & 0xFF) / 255.0
        let g = Double((hex >> 8) & 0xFF) / 255.0
        let b = Double(hex & 0xFF) / 255.0
        self.init(.sRGB, red: r, green: g, blue: b, opacity: alpha)
    }
}
