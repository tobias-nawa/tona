// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Items the Share Extension could not stage, by reason, so the sheet can say what was left out instead of
/// silently saving fewer files than the user shared.
public struct ShareSkippedItems: Equatable, Sendable {
    public var tooLarge: Int
    public var overCountLimit: Int
    public var unreadable: Int

    public init(tooLarge: Int = 0, overCountLimit: Int = 0, unreadable: Int = 0) {
        self.tooLarge = tooLarge
        self.overCountLimit = overCountLimit
        self.unreadable = unreadable
    }

    public var total: Int { tooLarge + overCountLimit + unreadable }

    /// One line per reason, or nil when nothing was skipped.
    public func message(language: AppLanguage) -> String? {
        var lines: [String] = []
        if tooLarge > 0 { lines.append(L10n.count("share.skippedTooLarge", tooLarge, language: language)) }
        if overCountLimit > 0 { lines.append(L10n.count("share.skippedOverLimit", overCountLimit, language: language)) }
        if unreadable > 0 { lines.append(L10n.count("share.skippedUnreadable", unreadable, language: language)) }
        return lines.isEmpty ? nil : lines.joined(separator: "\n")
    }

    /// The sheet closes by itself only when everything shared was handled; a skipped item keeps it open so the
    /// message is read.
    public func allowsAutoClose() -> Bool { total == 0 }
}
