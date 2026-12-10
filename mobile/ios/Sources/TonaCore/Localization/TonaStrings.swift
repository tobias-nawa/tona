// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Backwards-compatible facade forwarding to `L10n` (`Bundle.module` `.lproj/Localizable.strings`).
public enum TonaStrings: Sendable {
    public static func text(_ key: String, language: AppLanguage) -> String {
        L10n.t(key, language: language)
    }

    public static func format(_ key: String, count: Int, language: AppLanguage) -> String {
        L10n.count(key, count, language: language)
    }

    public static var en: [String: String] {
        L10n.catalog(for: .en)
    }

    public static var de: [String: String] {
        L10n.catalog(for: .de)
    }
}
