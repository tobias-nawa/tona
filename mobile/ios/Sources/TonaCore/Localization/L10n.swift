// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Runtime-switchable localization backed by Apple `.lproj/Localizable.strings` resources in `Bundle.module`.
public enum L10n: Sendable {
    private static let cachedEnglish: [String: String] = loadCatalog(for: .en)
    private static let cachedGerman: [String: String] = loadCatalog(for: .de)

    public static func systemDefault(preferredLanguages: [String] = Locale.preferredLanguages) -> AppLanguage {
        for identifier in preferredLanguages {
            let normalized = identifier.lowercased()
            if normalized.hasPrefix("de") {
                return .de
            }
            if normalized.hasPrefix("en") {
                return .en
            }
        }
        return .en
    }

    public static func catalog(for language: AppLanguage) -> [String: String] {
        switch language {
        case .en: return cachedEnglish
        case .de: return cachedGerman
        }
    }

    public static var allKeys: Set<String> {
        Set(cachedEnglish.keys).union(cachedGerman.keys)
    }

    public static func t(_ key: String, language: AppLanguage) -> String {
        switch language {
        case .en:
            return cachedEnglish[key] ?? localizedFromBundle(key, language: .en) ?? key
        case .de:
            return cachedGerman[key]
                ?? localizedFromBundle(key, language: .de)
                ?? cachedEnglish[key]
                ?? key
        }
    }

    public static func t(_ key: String, language: AppLanguage, args: [String: String]) -> String {
        var result = t(key, language: language)
        for (placeholder, value) in args {
            result = result.replacingOccurrences(of: "{\(placeholder)}", with: value)
        }
        return result
    }

    public static func count(_ key: String, _ value: Int, language: AppLanguage) -> String {
        t(key, language: language, args: ["n": String(value)])
    }

    private static func localizedFromBundle(_ key: String, language: AppLanguage) -> String? {
        guard let path = Bundle.module.path(forResource: language.rawValue, ofType: "lproj"),
              let bundle = Bundle(path: path) else {
            return nil
        }
        let sentinel = "__TONA_MISSING_KEY__"
        let value = bundle.localizedString(forKey: key, value: sentinel, table: "Localizable")
        return value == sentinel ? nil : value
    }

    private static func loadCatalog(for language: AppLanguage) -> [String: String] {
        let subdir = "\(language.rawValue).lproj"
        if let url = Bundle.module.url(forResource: "Localizable", withExtension: "strings", subdirectory: subdir) {
            if let parsed = parseStringsFile(at: url), !parsed.isEmpty {
                return parsed
            }
            #if canImport(Darwin)
            if let dict = NSDictionary(contentsOf: url) as? [String: String], !dict.isEmpty {
                return dict
            }
            #endif
        }
        if let path = Bundle.module.path(forResource: language.rawValue, ofType: "lproj"),
           let bundle = Bundle(path: path),
           let url = bundle.url(forResource: "Localizable", withExtension: "strings") {
            if let parsed = parseStringsFile(at: url), !parsed.isEmpty {
                return parsed
            }
        }
        return [:]
    }

    internal static func parseStringsFile(at url: URL) -> [String: String]? {
        guard let raw = try? String(contentsOf: url, encoding: .utf8) else {
            return nil
        }
        return parseStringsContent(raw)
    }

    internal static func parseStringsContent(_ content: String) -> [String: String] {
        var result: [String: String] = [:]
        var index = content.startIndex

        func skipWhitespaceAndComments() {
            while index < content.endIndex {
                let ch = content[index]
                if ch.isWhitespace {
                    index = content.index(after: index)
                    continue
                }
                if ch == "/" {
                    let next = content.index(after: index)
                    if next < content.endIndex && content[next] == "*" {
                        index = content.index(after: next)
                        while index < content.endIndex {
                            let c = content[index]
                            let n = content.index(after: index)
                            if c == "*" && n < content.endIndex && content[n] == "/" {
                                index = content.index(after: n)
                                break
                            }
                            index = n
                        }
                        continue
                    }
                    if next < content.endIndex && content[next] == "/" {
                        while index < content.endIndex && content[index] != "\n" {
                            index = content.index(after: index)
                        }
                        continue
                    }
                }
                break
            }
        }

        func readQuotedString() -> String? {
            guard index < content.endIndex && content[index] == "\"" else { return nil }
            index = content.index(after: index)
            var out = ""
            while index < content.endIndex {
                let ch = content[index]
                index = content.index(after: index)
                if ch == "\"" {
                    return out
                }
                if ch == "\\" && index < content.endIndex {
                    let esc = content[index]
                    index = content.index(after: index)
                    switch esc {
                    case "n": out.append("\n")
                    case "r": out.append("\r")
                    case "t": out.append("\t")
                    case "\"": out.append("\"")
                    case "\\": out.append("\\")
                    case "U", "u":
                        var hex = ""
                        for _ in 0..<4 where index < content.endIndex {
                            hex.append(content[index])
                            index = content.index(after: index)
                        }
                        if let scalarValue = UInt32(hex, radix: 16),
                           let scalar = UnicodeScalar(scalarValue) {
                            out.append(Character(scalar))
                        }
                    default:
                        out.append(esc)
                    }
                } else {
                    out.append(ch)
                }
            }
            return nil
        }

        while index < content.endIndex {
            skipWhitespaceAndComments()
            guard index < content.endIndex else { break }
            guard let key = readQuotedString() else {
                index = content.index(after: index)
                continue
            }
            skipWhitespaceAndComments()
            guard index < content.endIndex && content[index] == "=" else { continue }
            index = content.index(after: index)
            skipWhitespaceAndComments()
            guard let value = readQuotedString() else { continue }
            result[key] = value
            skipWhitespaceAndComments()
            if index < content.endIndex && content[index] == ";" {
                index = content.index(after: index)
            }
        }
        return result
    }
}
