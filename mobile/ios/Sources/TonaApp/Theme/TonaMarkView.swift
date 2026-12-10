// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI

public struct TonaMarkView: View {
    public var height: CGFloat = 22
    public var showWordmark: Bool = false

    @Environment(\.colorScheme) private var colorScheme

    public init(height: CGFloat = 22, showWordmark: Bool = false) {
        self.height = height
        self.showWordmark = showWordmark
    }

    public var body: some View {
        HStack(spacing: height * 0.32) {
            TunaPixelFishCanvas()
                .frame(width: height * 1.88, height: height)
                .shadow(
                    color: colorScheme == .dark
                        ? Color(hex: 0x020710, alpha: 0.68)
                        : Color(hex: 0x0A2A44, alpha: 0.36),
                    radius: 1.5,
                    x: 0,
                    y: 1
                )
            if showWordmark {
                Text("tona")
                    .font(wordmarkFont)
                    .foregroundStyle(colorScheme == .dark ? Color(hex: 0xF1F5F9) : Color(hex: 0x102A43))
            }
        }
        .accessibilityLabel("tona")
    }

    private var wordmarkFont: Font {
        if height >= 26 {
            return TonaFont.mono(.title2, weight: .bold)
        }
        if height >= 22 {
            return TonaFont.mono(.title3, weight: .bold)
        }
        return TonaFont.mono(.headline, weight: .bold)
    }
}

public struct TonaAppIconTile: View {
    public var size: CGFloat = 56
    @Environment(\.colorScheme) private var colorScheme

    public init(size: CGFloat = 56) {
        self.size = size
    }

    public var body: some View {
        let isDark = colorScheme == .dark
        let gradient = LinearGradient(
            colors: isDark
                ? [Color(hex: 0x1C3356), Color(hex: 0x0E1C33)]
                : [Color(hex: 0xF8FCFF), Color(hex: 0xE3EFF8)],
            startPoint: .top,
            endPoint: .bottom
        )
        ZStack {
            RoundedRectangle(cornerRadius: size * 0.232, style: .continuous)
                .fill(gradient)
                .overlay(
                    RoundedRectangle(cornerRadius: size * 0.232, style: .continuous)
                        .stroke(isDark ? Color(hex: 0x2B4975) : Color(hex: 0xCDE0ED), lineWidth: 1)
                )
            TunaPixelFishCanvas()
                .frame(width: size * 0.72, height: size * 0.38)
        }
        .frame(width: size, height: size)
        .shadow(
            color: isDark ? Color.black.opacity(0.44) : Color(hex: 0x0A2A44, alpha: 0.14),
            radius: 7,
            x: 0,
            y: 3
        )
        .accessibilityHidden(true)
    }
}

private struct TunaPixelFishCanvas: View {
    // Exact 20x10 Tuna pixel geometry from docs/app/design-guide.md and tona-mobile-prototype.html.
    private static let topPixels: [(Int, Int)] = [
        (8, 0), (9, 0),
        (0, 1), (7, 1), (8, 1),
        (1, 2), (2, 2), (5, 2), (7, 2), (8, 2), (9, 2), (10, 2), (11, 2),
        (2, 3), (3, 3), (5, 3), (6, 3), (7, 3), (8, 3), (9, 3), (10, 3), (11, 3), (12, 3), (13, 3), (14, 3),
        (3, 4), (4, 4), (5, 4), (6, 4), (7, 4), (8, 4), (9, 4), (10, 4), (11, 4), (12, 4), (13, 4), (14, 4), (15, 4),
    ]

    private static let midPixels: [(Int, Int)] = [
        (9, 1), (12, 2), (16, 4),
        (3, 5), (4, 5), (5, 5), (6, 5), (7, 5), (8, 5), (9, 5), (10, 5), (11, 5), (12, 5), (13, 5), (14, 5), (15, 5), (17, 5),
        (2, 6), (3, 6), (18, 6),
        (1, 7), (2, 7),
        (0, 8), (8, 8), (9, 8),
        (9, 9),
    ]

    private static let finPixels: [(Int, Int)] = [
        (5, 6), (6, 6), (7, 6), (8, 6),
        (6, 7), (7, 7), (8, 7),
    ]

    private static let bellyPixels: [(Int, Int)] = [
        (9, 6), (10, 6), (11, 6), (12, 6), (13, 6), (14, 6), (15, 6), (16, 6), (17, 6),
        (9, 7), (10, 7), (11, 7), (12, 7), (13, 7), (14, 7), (15, 7), (16, 7),
        (11, 8), (12, 8), (13, 8), (14, 8),
    ]

    private static let eyePixels: [(Int, Int)] = [(16, 5)]

    var body: some View {
        Canvas { context, size in
            let step = min(size.width / 19.0, size.height / 10.0)
            let cell = step * 0.84
            let corner = cell * 0.24
            let offsetX = (size.width - step * 19.0) / 2.0
            let offsetY = (size.height - step * 10.0) / 2.0

            func draw(_ pixels: [(Int, Int)], color: Color) {
                for (px, py) in pixels {
                    let rect = CGRect(
                        x: offsetX + CGFloat(px) * step,
                        y: offsetY + CGFloat(py) * step,
                        width: cell,
                        height: cell
                    )
                    context.fill(Path(roundedRect: rect, cornerRadius: corner), with: .color(color))
                }
            }

            draw(Self.topPixels, color: TonaPalette.tunaTop)
            draw(Self.midPixels, color: TonaPalette.tunaMid)
            draw(Self.finPixels, color: TonaPalette.tunaFin)
            draw(Self.bellyPixels, color: TonaPalette.tunaBelly)
            draw(Self.eyePixels, color: TonaPalette.tunaEye)
        }
    }
}
