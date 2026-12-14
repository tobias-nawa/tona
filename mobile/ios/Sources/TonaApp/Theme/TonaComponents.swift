// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI

public struct TonaPrimaryButtonStyle: ButtonStyle {
    @Environment(\.colorScheme) private var scheme

    public init() {}

    public func makeBody(configuration: Configuration) -> some View {
        let palette = TonaPalette.forScheme(scheme)
        configuration.label
            .font(TonaFont.subheadline(weight: .semibold))
            .foregroundStyle(palette.ctaInk)
            .frame(minHeight: 44)
            .padding(.horizontal, 16)
            .background(configuration.isPressed ? palette.ctaHover : palette.cta)
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
    }
}

public struct TonaSecondaryButtonStyle: ButtonStyle {
    @Environment(\.colorScheme) private var scheme

    public init() {}

    public func makeBody(configuration: Configuration) -> some View {
        let palette = TonaPalette.forScheme(scheme)
        configuration.label
            .font(TonaFont.subheadline(weight: .medium))
            .foregroundStyle(palette.ink)
            .frame(minHeight: 44)
            .padding(.horizontal, 16)
            .background(configuration.isPressed ? palette.hover : palette.sheet)
            .overlay(
                RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                    .stroke(palette.lineStrong, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
    }
}

public struct TonaSegmentedControl<Item: Hashable & Identifiable>: View {
    public let items: [Item]
    @Binding public var selection: Item
    public let idPrefix: String?
    public let label: (Item) -> String

    @Environment(\.colorScheme) private var scheme

    public init(
        items: [Item],
        selection: Binding<Item>,
        idPrefix: String? = nil,
        label: @escaping (Item) -> String
    ) {
        self.items = items
        self._selection = selection
        self.idPrefix = idPrefix
        self.label = label
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        HStack(spacing: 2) {
            ForEach(items) { item in
                let active = item == selection
                Button {
                    withAnimation(.easeInOut(duration: 0.14)) {
                        selection = item
                    }
                } label: {
                    Text(label(item))
                        .font(TonaFont.footnote(weight: active ? .semibold : .medium))
                        .foregroundStyle(active ? palette.ink : palette.muted)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                        .frame(maxWidth: .infinity, minHeight: 30)
                        .padding(.horizontal, 8)
                        .background(active ? palette.sheet : Color.clear)
                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                        .shadow(color: active ? Color.black.opacity(scheme == .dark ? 0.34 : 0.06) : .clear, radius: 2, y: 1)
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier(segmentIdentifier(for: item))
            }
        }
        .padding(3)
        .background(palette.surface)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    private func segmentIdentifier(for item: Item) -> String {
        guard let prefix = idPrefix else { return "" }
        return "\(prefix).\(item.id)"
    }
}

public struct DemoModeBanner: View {
    public let message: String
    public let actionTitle: String
    public let onConnect: () -> Void

    @Environment(\.colorScheme) private var scheme

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Text(message)
                    .font(TonaFont.footnote())
                    .foregroundStyle(palette.muted)
                    .lineLimit(1)
                Spacer(minLength: 8)
                Button(actionTitle, action: onConnect)
                    .font(TonaFont.footnote(weight: .medium))
                    .foregroundStyle(palette.inkSoft)
                    .buttonStyle(.plain)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 7)
            .background(palette.surface)
            Divider().overlay(palette.lineSubtle)
        }
    }
}

public struct TonaToastView: View {
    public let message: String
    @Environment(\.colorScheme) private var scheme

    public var body: some View {
        Text(message)
            .font(TonaFont.footnote(weight: .medium))
            .foregroundStyle(Color(hex: 0xF8FAFC))
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(scheme == .dark ? Color(hex: 0x2C313D) : Color(hex: 0x0F1722))
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
            .shadow(color: Color.black.opacity(0.24), radius: 14, y: 6)
            .padding(.horizontal, 16)
    }
}

public struct InlineErrorBanner: View {
    public let message: String
    public let dismissLabel: String
    public let accessibilityID: String
    public let onDismiss: () -> Void

    @Environment(\.colorScheme) private var scheme

    public init(
        message: String,
        dismissLabel: String,
        accessibilityID: String = "inline.errorBanner",
        onDismiss: @escaping () -> Void
    ) {
        self.message = message
        self.dismissLabel = dismissLabel
        self.accessibilityID = accessibilityID
        self.onDismiss = onDismiss
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle")
                .font(TonaFont.footnote(weight: .semibold))
                .foregroundStyle(palette.danger)
            Text(message)
                .font(TonaFont.footnote())
                .foregroundStyle(palette.ink)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 6)
            Button(dismissLabel, action: onDismiss)
                .font(TonaFont.caption(weight: .semibold))
                .foregroundStyle(palette.muted)
                .buttonStyle(.plain)
                .accessibilityIdentifier("\(accessibilityID).dismiss")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .background(palette.surface)
        .overlay(
            RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                .stroke(palette.danger.opacity(0.45), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier(accessibilityID)
    }
}
