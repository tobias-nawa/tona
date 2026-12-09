// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import XCTest
@testable import TonaCore

final class PairingURLTests: XCTestCase {
    func testParsesLANFragmentPairingURL() throws {
        let sampleCode = String(repeating: "a1", count: 8)
        let parsed = try PairingURLParser.parse("http://192.168.1.50:8667/#token=\(sampleCode)")
        XCTAssertEqual(parsed.baseURL.absoluteString, "http://192.168.1.50:8667")
        XCTAssertEqual(parsed.token, sampleCode)
        XCTAssertEqual(parsed.origin, "http://192.168.1.50:8667")
        XCTAssertEqual(parsed.transport, .lan)
    }

    func testParsesHTTPSCustomSchemeWrapper() throws {
        let sampleCode = String(repeating: "b2", count: 8)
        let wrapped = "tona://pair?url=https%3A%2F%2Ftona.ts.net%2F%23token%3D\(sampleCode)"
        let parsed = try PairingURLParser.parse(wrapped)
        XCTAssertEqual(parsed.baseURL.absoluteString, "https://tona.ts.net")
        XCTAssertEqual(parsed.token, sampleCode)
        XCTAssertEqual(parsed.origin, "https://tona.ts.net")
        XCTAssertEqual(parsed.transport, .https)
    }

    func testParsesManualURLWithoutSchemeOrToken() throws {
        let parsed = try PairingURLParser.parse("192.168.1.50:8667")
        XCTAssertEqual(parsed.baseURL.absoluteString, "http://192.168.1.50:8667")
        XCTAssertNil(parsed.token)
        XCTAssertEqual(parsed.origin, "http://192.168.1.50:8667")
    }

    func testRejectsUnsupportedSchemeAndShortToken() {
        let sampleCode = String(repeating: "c", count: 12)
        XCTAssertThrowsError(try PairingURLParser.parse("ftp://192.168.1.50:8667/#token=\(sampleCode)")) { error in
            XCTAssertEqual(error as? PairingURLError, .unsupportedScheme)
        }
        XCTAssertThrowsError(try PairingURLParser.parse("http://192.168.1.50:8667/#token=short")) { error in
            XCTAssertEqual(error as? PairingURLError, .invalidToken)
        }
    }

    func testExtractsSessionCookieFromSetCookieHeader() {
        let header = "tona_app_8667=aaaa0000aaaa0000; Path=/; Max-Age=2592000; HttpOnly; SameSite=Strict"
        XCTAssertEqual(
            PairingURLParser.extractSessionCookie(from: header),
            "tona_app_8667=aaaa0000aaaa0000"
        )
    }
}
