// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import XCTest
@testable import TonaCore

final class TonaStringsTests: XCTestCase {
    func testEveryEnglishKeyHasGermanTranslation() {
        for key in TonaStrings.en.keys {
            let value = TonaStrings.de[key]
            XCTAssertNotNil(value, "Missing German translation for key: \(key)")
            XCTAssertFalse(value?.isEmpty ?? true, "Empty German translation for key: \(key)")
        }
    }

    func testFormatSubstitutesCountPlaceholder() {
        XCTAssertEqual(TonaStrings.format("canvas.addedMany", count: 3, language: .en), "Added 3 widgets to Canvas")
        XCTAssertEqual(TonaStrings.format("canvas.addedMany", count: 3, language: .de), "3 Widgets im Canvas")
    }
}
