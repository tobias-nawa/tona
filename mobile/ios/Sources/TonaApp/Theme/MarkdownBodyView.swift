// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI

/// Lightweight first-party Markdown block renderer for notes and structured prose.
public struct MarkdownBodyView: View {
    public let markdown: String
    public let palette: TonaPalette

    public init(markdown: String, palette: TonaPalette) {
        self.markdown = markdown
        self.palette = palette
    }

    public var body: some View {
        let blocks = MarkdownBlockParser.parse(markdown)
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                renderBlock(block)
            }
        }
        .textSelection(.enabled)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func renderBlock(_ block: MarkdownBlock) -> some View {
        switch block {
        case let .heading(level, text):
            Text(inlineAttributed(text))
                .font(headingFont(level))
                .foregroundStyle(palette.ink)
                .padding(.top, level == 1 ? 4 : 6)

        case let .paragraph(text):
            Text(inlineAttributed(text))
                .font(TonaFont.callout())
                .lineSpacing(5)
                .foregroundStyle(palette.inkBody)

        case let .bullet(text):
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("\u{2022}")
                    .font(TonaFont.callout(weight: .semibold))
                    .foregroundStyle(palette.muted)
                Text(inlineAttributed(text))
                    .font(TonaFont.callout())
                    .lineSpacing(4)
                    .foregroundStyle(palette.inkBody)
            }
            .padding(.leading, 4)

        case let .numbered(prefix, text):
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(prefix)
                    .font(TonaFont.mono(.subheadline, weight: .medium))
                    .foregroundStyle(palette.muted)
                Text(inlineAttributed(text))
                    .font(TonaFont.callout())
                    .lineSpacing(4)
                    .foregroundStyle(palette.inkBody)
            }
            .padding(.leading, 4)

        case let .checklist(checked, text):
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Image(systemName: checked ? "checkmark.square.fill" : "square")
                    .font(TonaFont.subheadline())
                    .foregroundStyle(checked ? palette.accent : palette.muted)
                Text(inlineAttributed(text))
                    .font(TonaFont.callout())
                    .lineSpacing(4)
                    .strikethrough(checked, color: palette.muted)
                    .foregroundStyle(checked ? palette.muted : palette.inkBody)
            }
            .padding(.leading, 2)

        case let .quote(text):
            HStack(alignment: .top, spacing: 10) {
                Capsule()
                    .fill(palette.lineStrong)
                    .frame(width: 2.5)
                Text(inlineAttributed(text))
                    .font(TonaFont.subheadline())
                    .italic()
                    .lineSpacing(4)
                    .foregroundStyle(palette.inkSoft)
            }
            .fixedSize(horizontal: false, vertical: true)
            .padding(.vertical, 2)

        case let .code(language, content):
            VStack(alignment: .leading, spacing: 4) {
                if !language.isEmpty {
                    Text(language)
                        .font(TonaFont.mono(.caption2, weight: .medium))
                        .foregroundStyle(palette.muted)
                }
                ScrollView(.horizontal, showsIndicators: false) {
                    Text(content)
                        .font(TonaFont.mono(.footnote))
                        .foregroundStyle(palette.ink)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(palette.subpane)
            .overlay(
                RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                    .stroke(palette.line, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))

        case .divider:
            Divider()
                .overlay(palette.line)
                .padding(.vertical, 4)
        }
    }

    private func headingFont(_ level: Int) -> Font {
        switch level {
        case 1: return TonaFont.title3()
        case 2: return TonaFont.headline()
        case 3: return TonaFont.callout(weight: .semibold)
        default: return TonaFont.subheadline(weight: .semibold)
        }
    }

    private func inlineAttributed(_ raw: String) -> AttributedString {
        if let parsed = try? AttributedString(
            markdown: raw,
            options: AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        ) {
            return parsed
        }
        return AttributedString(raw)
    }
}

enum MarkdownBlock: Equatable {
    case heading(Int, String)
    case paragraph(String)
    case bullet(String)
    case numbered(String, String)
    case checklist(Bool, String)
    case quote(String)
    case code(String, String)
    case divider
}

enum MarkdownBlockParser {
    static func parse(_ source: String) -> [MarkdownBlock] {
        let lines = source.replacingOccurrences(of: "\r\n", with: "\n").components(separatedBy: "\n")
        var blocks: [MarkdownBlock] = []
        var paragraphLines: [String] = []
        var inCode = false
        var codeLang = ""
        var codeLines: [String] = []

        func flushParagraph() {
            guard !paragraphLines.isEmpty else { return }
            blocks.append(.paragraph(paragraphLines.joined(separator: "\n")))
            paragraphLines.removeAll()
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if inCode {
                if trimmed.hasPrefix("```") {
                    blocks.append(.code(codeLang, codeLines.joined(separator: "\n")))
                    codeLines.removeAll()
                    codeLang = ""
                    inCode = false
                } else {
                    codeLines.append(line)
                }
                continue
            }

            if trimmed.hasPrefix("```") {
                flushParagraph()
                inCode = true
                codeLang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                continue
            }

            if trimmed.isEmpty {
                flushParagraph()
                continue
            }

            if trimmed == "---" || trimmed == "***" || trimmed == "___" {
                flushParagraph()
                blocks.append(.divider)
                continue
            }

            if let heading = parseHeading(trimmed) {
                flushParagraph()
                blocks.append(heading)
                continue
            }

            if let check = parseChecklist(trimmed) {
                flushParagraph()
                blocks.append(check)
                continue
            }

            if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") {
                flushParagraph()
                blocks.append(.bullet(String(trimmed.dropFirst(2))))
                continue
            }

            if let numbered = parseNumbered(trimmed) {
                flushParagraph()
                blocks.append(numbered)
                continue
            }

            if trimmed.hasPrefix("> ") {
                flushParagraph()
                blocks.append(.quote(String(trimmed.dropFirst(2))))
                continue
            }

            paragraphLines.append(line)
        }

        if inCode {
            blocks.append(.code(codeLang, codeLines.joined(separator: "\n")))
        }
        flushParagraph()
        return blocks
    }

    private static func parseHeading(_ line: String) -> MarkdownBlock? {
        var level = 0
        for ch in line {
            if ch == "#" {
                level += 1
            } else {
                break
            }
        }
        guard level >= 1 && level <= 6 else { return nil }
        let rest = line.dropFirst(level)
        guard rest.first == " " else { return nil }
        return .heading(level, String(rest.dropFirst()).trimmingCharacters(in: .whitespaces))
    }

    private static func parseChecklist(_ line: String) -> MarkdownBlock? {
        for prefix in ["- [ ] ", "* [ ] "] {
            if line.hasPrefix(prefix) {
                return .checklist(false, String(line.dropFirst(prefix.count)))
            }
        }
        for prefix in ["- [x] ", "- [X] ", "* [x] ", "* [X] "] {
            if line.hasPrefix(prefix) {
                return .checklist(true, String(line.dropFirst(prefix.count)))
            }
        }
        return nil
    }

    private static func parseNumbered(_ line: String) -> MarkdownBlock? {
        guard let dot = line.firstIndex(of: ".") else { return nil }
        let digits = line[..<dot]
        guard !digits.isEmpty && digits.allSatisfy(\.isNumber) else { return nil }
        let afterDot = line.index(after: dot)
        guard afterDot < line.endIndex && line[afterDot] == " " else { return nil }
        let contentStart = line.index(after: afterDot)
        return .numbered("\(digits).", String(line[contentStart...]))
    }
}
