// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class LocalizationParityTests: XCTestCase {
    private static let allowedIdenticalLoanwords: Set<String> = [
        "Tona", "Chat", "Canvas", "OK", "LAN", "VPN", "QR", "PDF", "URL", "System",
    ]

    func testCatalogsLoadFromModuleBundleAndAreSubstantial() {
        let en = L10n.catalog(for: .en)
        let de = L10n.catalog(for: .de)
        XCTAssertGreaterThanOrEqual(en.count, 100, "Expected full English catalog in Bundle.module")
        XCTAssertGreaterThanOrEqual(de.count, 100, "Expected full German catalog in Bundle.module")
    }

    func testEnglishAndGermanHaveExactKeyParity() {
        let enKeys = Set(L10n.catalog(for: .en).keys)
        let deKeys = Set(L10n.catalog(for: .de).keys)
        let missingInDe = enKeys.subtracting(deKeys).sorted()
        let extraInDe = deKeys.subtracting(enKeys).sorted()
        XCTAssertTrue(missingInDe.isEmpty, "Keys missing in German catalog: \(missingInDe)")
        XCTAssertTrue(extraInDe.isEmpty, "Extra keys in German catalog: \(extraInDe)")
    }

    func testNoEmptyStringsInEitherCatalog() {
        for (lang, catalog) in [(AppLanguage.en, L10n.catalog(for: .en)), (AppLanguage.de, L10n.catalog(for: .de))] {
            for (key, value) in catalog {
                XCTAssertFalse(
                    value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    "Empty localized string for \(lang.rawValue): \(key)"
                )
            }
        }
    }

    func testPlaceholderParityAcrossAllKeys() {
        let en = L10n.catalog(for: .en)
        let de = L10n.catalog(for: .de)
        for key in en.keys.sorted() {
            guard let enVal = en[key], let deVal = de[key] else { continue }
            let enTokens = extractPlaceholders(from: enVal)
            let deTokens = extractPlaceholders(from: deVal)
            XCTAssertEqual(
                enTokens,
                deTokens,
                "Placeholder mismatch for key '\(key)': EN=\(enTokens) DE=\(deTokens)"
            )
        }
    }

    func testNoUntranslatedIdenticalStringsOutsideLoanwordAllowlist() {
        let en = L10n.catalog(for: .en)
        let de = L10n.catalog(for: .de)
        var untranslated: [String] = []
        for key in en.keys.sorted() {
            guard let enVal = en[key], let deVal = de[key] else { continue }
            if enVal == deVal && !Self.allowedIdenticalLoanwords.contains(enVal) {
                untranslated.append("\(key) = \"\(enVal)\"")
            }
        }
        XCTAssertTrue(
            untranslated.isEmpty,
            "Identical EN/DE strings outside loanword allowlist: \(untranslated.joined(separator: ", "))"
        )
    }

    func testSystemDefaultLanguageDetection() {
        XCTAssertEqual(L10n.systemDefault(preferredLanguages: ["de-DE", "en-US"]), .de)
        XCTAssertEqual(L10n.systemDefault(preferredLanguages: ["en-GB", "de-DE"]), .en)
        XCTAssertEqual(L10n.systemDefault(preferredLanguages: ["fr-FR", "de-AT"]), .de)
        XCTAssertEqual(L10n.systemDefault(preferredLanguages: ["ja-JP"]), .en)
        XCTAssertEqual(L10n.systemDefault(preferredLanguages: []), .en)
    }

    func testArgumentSubstitutionAndCountFormatting() {
        XCTAssertEqual(
            L10n.count("sync.offlinePendingMany", 3, language: .en),
            "Offline \u{00B7} 3 pending changes"
        )
        XCTAssertEqual(
            L10n.count("sync.offlinePendingMany", 3, language: .de),
            "Offline \u{00B7} 3 ausstehende \u{00C4}nderungen"
        )
        XCTAssertEqual(
            L10n.t("pairing.confirmMessage", language: .en, args: ["host": "192.168.1.50:8667", "scheme": "HTTP"]),
            "Connect to 192.168.1.50:8667 over HTTP."
        )
    }

    func testLocalizedErrorDescriptionsResolveFromCatalog() {
        let pairingCases: [PairingURLError] = [
            .emptyInput, .invalidURL, .unsupportedScheme, .missingHost,
            .publicHTTPBlocked, .invalidToken, .missingToken, .appLocked, .unverifiedSession,
        ]
        for err in pairingCases {
            let desc = err.errorDescription ?? ""
            XCTAssertFalse(desc.isEmpty, "Expected localized description for \(err)")
            XCTAssertFalse(desc.hasPrefix("error."), "Unresolved localization key for \(err): \(desc)")
        }

        let apiErr = TonaAPIError(statusCode: 503, code: "unavailable", message: "")
        let apiDesc = apiErr.errorDescription ?? ""
        XCTAssertTrue(apiDesc.contains("503"), "Expected status code in fallback error description: \(apiDesc)")
        XCTAssertFalse(apiDesc.hasPrefix("error."), "Unresolved localization key for TonaAPIError: \(apiDesc)")
    }

    private func extractPlaceholders(from text: String) -> Set<String> {
        var tokens: Set<String> = []
        var idx = text.startIndex
        while idx < text.endIndex {
            if text[idx] == "{" {
                let start = text.index(after: idx)
                if let end = text[start...].firstIndex(of: "}") {
                    let token = String(text[start..<end])
                    if !token.isEmpty {
                        tokens.insert(token)
                    }
                    idx = text.index(after: end)
                    continue
                }
            }
            idx = text.index(after: idx)
        }
        return tokens
    }
}
