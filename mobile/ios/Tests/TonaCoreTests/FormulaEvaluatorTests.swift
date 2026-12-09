// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import XCTest
@testable import TonaCore

final class FormulaEvaluatorTests: XCTestCase {
    func testBasicArithmeticAndPrecedence() {
        XCTAssertEqual(FormulaEvaluator.evaluate("2450 * 1.19"), "2915.5")
        XCTAssertEqual(FormulaEvaluator.evaluate("2 + 3 * 4"), "14")
        XCTAssertEqual(FormulaEvaluator.evaluate("(2 + 3) * 4"), "20")
        XCTAssertEqual(FormulaEvaluator.evaluate("612.40 - 226.72"), "385.68")
        XCTAssertEqual(FormulaEvaluator.evaluate("-5 + 12"), "7")
    }

    func testCommaDecimalAndUnicodeOperators() {
        XCTAssertEqual(FormulaEvaluator.evaluate("10,5 \u{00D7} 2"), "21")
        XCTAssertEqual(FormulaEvaluator.evaluate("100 \u{00F7} 4"), "25")
    }

    func testRejectsDivisionByZeroAndInvalidSyntax() {
        XCTAssertNil(FormulaEvaluator.evaluate("10 / 0"))
        XCTAssertNil(FormulaEvaluator.evaluate("10 + "))
        XCTAssertNil(FormulaEvaluator.evaluate("alert(1)"))
        XCTAssertNil(FormulaEvaluator.evaluate(""))
    }
}
