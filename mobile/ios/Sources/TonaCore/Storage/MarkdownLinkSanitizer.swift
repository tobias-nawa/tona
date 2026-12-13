// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Parses inline Markdown into an `AttributedString` and strips any `.link` attribute whose URL is
/// not an `https://` URL with a non-empty host and no userinfo (`user` or `password`).
public enum MarkdownLinkSanitizer {
    public static func isAllowedLinkURL(_ url: URL) -> Bool {
        guard url.scheme?.lowercased() == "https" else { return false }
        if url.user != nil || url.password != nil { return false }
        if let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
           components.user != nil || components.password != nil {
            return false
        }
        guard let host = url.host, !host.isEmpty else { return false }
        return true
    }

    public static func sanitize(_ attributed: AttributedString) -> AttributedString {
        var sanitized = attributed
        let blockedRanges = sanitized.runs.compactMap { run -> Range<AttributedString.Index>? in
            guard let url = run.link, !isAllowedLinkURL(url) else { return nil }
            return run.range
        }
        for range in blockedRanges {
            sanitized[range].link = nil
        }
        return sanitized
    }

    public static func inlineAttributed(_ raw: String) -> AttributedString {
        if let parsed = try? AttributedString(
            markdown: raw,
            options: AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        ) {
            return sanitize(parsed)
        }
        return AttributedString(raw)
    }
}
