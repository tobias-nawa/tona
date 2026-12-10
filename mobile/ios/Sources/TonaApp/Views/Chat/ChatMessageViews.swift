// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct ChatMessageRow: View {
    public let message: ChatMessage
    public let canvasWidgetCount: Int
    public let onOpenDocument: (String) -> Void
    public let onOpenNote: (String) -> Void
    public let onOpenCanvas: () -> Void

    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        if message.role == "user" {
            HStack {
                Spacer(minLength: 48)
                Text(message.content)
                    .font(.system(size: 14.5))
                    .foregroundStyle(palette.ink)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(palette.surface)
                    .clipShape(RoundedRectangle(cornerRadius: TonaRadius.lg, style: .continuous))
            }
        } else {
            VStack(alignment: .leading, spacing: 10) {
                Text(attributedProse(message.content, citations: message.citations ?? [], palette: palette))
                    .font(.system(size: 15))
                    .lineSpacing(4)
                    .foregroundStyle(palette.inkBody)
                    .textSelection(.enabled)

                if let citations = message.citations, !citations.isEmpty {
                    inlineCitationLinks(citations, palette: palette)
                    sourcesStrip(citations, palette: palette)
                }

                if canvasWidgetCount > 0 {
                    canvasCueButton(count: canvasWidgetCount, palette: palette)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func attributedProse(_ raw: String, citations: [Citation], palette: TonaPalette) -> AttributedString {
        if let parsed = try? AttributedString(
            markdown: raw,
            options: AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        ) {
            return parsed
        }
        return AttributedString(raw)
    }

    private func inlineCitationLinks(_ citations: [Citation], palette: TonaPalette) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 10) {
                ForEach(Array(citations.enumerated()), id: \.element.id) { index, cite in
                    Button {
                        if cite.kind == "note" {
                            onOpenNote(cite.id)
                        } else {
                            onOpenDocument(cite.id)
                        }
                    } label: {
                        HStack(alignment: .firstTextBaseline, spacing: 3) {
                            Text(cite.displayLabel)
                                .font(.system(size: 13, weight: .regular))
                                .foregroundStyle(palette.inkSoft)
                            Text("[\(index + 1)]")
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(palette.muted)
                        }
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private func sourcesStrip(_ citations: [Citation], palette: TonaPalette) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                Text(appState.t("chat.sources"))
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(palette.muted)
                ForEach(citations) { cite in
                    Button {
                        if cite.kind == "note" {
                            onOpenNote(cite.id)
                        } else {
                            onOpenDocument(cite.id)
                        }
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: cite.kind == "note" ? "doc.text" : "doc")
                                .font(.system(size: 11))
                            Text(cite.title)
                                .font(.system(size: 12, weight: .regular))
                                .lineLimit(1)
                        }
                        .foregroundStyle(palette.muted)
                        .padding(.horizontal, 9)
                        .frame(height: 25)
                        .background(palette.subpane)
                        .overlay(
                            Capsule().stroke(palette.line, lineWidth: 0.75)
                        )
                        .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private func canvasCueButton(count: Int, palette: TonaPalette) -> some View {
        let label = count == 1
            ? appState.t("canvas.addedOne")
            : appState.tf("canvas.addedMany", count: count)
        return Button(action: onOpenCanvas) {
            HStack(spacing: 6) {
                Image(systemName: "square.grid.2x2")
                    .font(.system(size: 12))
                    .foregroundStyle(palette.muted)
                Text(label)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(palette.inkSoft)
                Image(systemName: "arrow.right")
                    .font(.system(size: 11))
                    .foregroundStyle(palette.muted)
            }
            .padding(.horizontal, 10)
            .frame(height: 30)
            .background(Color.clear)
            .overlay(
                RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                    .stroke(palette.line, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
        }
        .buttonStyle(.plain)
    }
}

public struct StreamingBubbleView: View {
    public let text: String
    @Environment(\.colorScheme) private var scheme

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        HStack(alignment: .top, spacing: 8) {
            if text.isEmpty {
                ProgressView().scaleEffect(0.85)
            } else {
                Text(text)
                    .font(.system(size: 15))
                    .lineSpacing(4)
                    .foregroundStyle(palette.inkBody)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

public struct EmptyChatWelcomeView: View {
    public let onSelectStarter: (String) -> Void
    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        let starters = [
            appState.t("chat.starter1"),
            appState.t("chat.starter2"),
            appState.t("chat.starter3"),
        ]
        VStack(spacing: 12) {
            Spacer(minLength: 32)
            TonaAppIconTile(size: 48)
            Text(appState.t("chat.emptyTitle"))
                .font(.system(size: 18, weight: .semibold))
                .foregroundStyle(palette.ink)
            Text(appState.t("chat.emptySub"))
                .font(.system(size: 13.5))
                .foregroundStyle(palette.muted)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 280)

            VStack(spacing: 8) {
                ForEach(starters, id: \.self) { prompt in
                    Button {
                        onSelectStarter(prompt)
                    } label: {
                        HStack {
                            Text(prompt)
                                .font(.system(size: 13.5))
                                .foregroundStyle(palette.inkBody)
                                .multilineTextAlignment(.leading)
                            Spacer()
                            Image(systemName: "arrow.right")
                                .font(.system(size: 12))
                                .foregroundStyle(palette.muted)
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 12)
                        .background(palette.subpane)
                        .overlay(
                            RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous)
                                .stroke(palette.line, lineWidth: 1)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.top, 8)
            Spacer(minLength: 24)
        }
    }
}
