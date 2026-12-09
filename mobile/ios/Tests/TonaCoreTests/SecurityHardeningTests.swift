// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

/// Security regression tests for A2 audit findings:
/// TONA-2026-12-A2-001, TONA-2026-12-A2-005, TONA-2026-12-A2-007, TONA-2026-12-A2-009.
final class SecurityHardeningTests: XCTestCase {
    private final class RedirectMockProtocol: URLProtocol, @unchecked Sendable {
        static var requestedURLs: [String] = []
        static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?

        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            if let url = request.url?.absoluteString {
                Self.requestedURLs.append(url)
            }
            guard let handler = Self.handler else {
                client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
                return
            }
            do {
                let (response, data) = try handler(request)
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: data)
                client?.urlProtocolDidFinishLoading(self)
            } catch {
                client?.urlProtocol(self, didFailWithError: error)
            }
        }

        override func stopLoading() {}
    }

    override func tearDown() {
        RedirectMockProtocol.requestedURLs = []
        RedirectMockProtocol.handler = nil
        super.tearDown()
    }

    // MARK: - TONA-2026-12-A2-001: Deep-Link Hijack & Unverified Tokenless Session

    func testDeepLinkStagingRefusesWhenLockedAndRejectsTokenlessURLs() throws {
        let token = String(repeating: "a1", count: 8)
        let validDeepLink = "tona://pair?url=https%3A%2F%2Fnew-host.ts.net%2F%23token%3D\(token)"
        let existing = PairedSession(
            serverName: "Home Mac",
            baseURL: URL(string: "http://192.168.1.50:8667")!,
            cookieHeader: "tona_app_8667=secret",
            transport: .lan
        )

        XCTAssertThrowsError(
            try PairingPolicy.stageDeepLink(validDeepLink, isLocked: true, existingSession: existing)
        ) { error in
            XCTAssertEqual(error as? PairingURLError, .appLocked)
        }

        let tokenlessDeepLink = "tona://pair?url=https%3A%2F%2Fevil.example"
        XCTAssertThrowsError(
            try PairingPolicy.stageDeepLink(tokenlessDeepLink, isLocked: false, existingSession: existing)
        ) { error in
            XCTAssertEqual(error as? PairingURLError, .missingToken)
        }

        let staged = try PairingPolicy.stageDeepLink(validDeepLink, isLocked: false, existingSession: existing)
        XCTAssertEqual(staged.targetHost, "new-host.ts.net")
        XCTAssertEqual(staged.targetScheme, "HTTPS")
        XCTAssertEqual(staged.replacesExistingHost, "192.168.1.50:8667")
    }

    func testPairVerifiedRejectsUnverifiedTokenlessURLWithoutPersisting() async {
        let sessionStore = InMemorySessionStore()
        let session = TonaHTTPClient.makeHardenedSession(protocolClasses: [RedirectMockProtocol.self])
        RedirectMockProtocol.handler = { request in
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: 401,
                httpVersion: nil,
                headerFields: nil
            )!
            return (response, Data())
        }

        do {
            _ = try await PairingPolicy.pairVerified(
                rawURL: "http://192.168.1.50:8667",
                sessionStore: sessionStore,
                urlSession: session
            )
            XCTFail("Expected tokenless unverified URL to fail pairing")
        } catch let err as PairingURLError {
            XCTAssertEqual(err, .unverifiedSession)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        XCTAssertNil(sessionStore.load(), "Unverified empty-cookie session must never be persisted")
    }

    // MARK: - TONA-2026-12-A2-005: Cross-Origin Redirect Cookie Leak & Ephemeral Cookie Storage

    func testHardenedSessionDisablesCookieStorageAndBlocksRedirects() async {
        let config = TonaHTTPClient.makeHardenedConfiguration()
        XCTAssertNil(config.httpCookieStorage)
        XCTAssertFalse(config.httpShouldSetCookies)
        XCTAssertEqual(config.httpCookieAcceptPolicy, .never)

        let hardened = TonaHTTPClient.makeHardenedSession(protocolClasses: [RedirectMockProtocol.self])
        let paired = PairedSession(
            serverName: "Home Mac",
            baseURL: URL(string: "http://192.168.1.50:8667")!,
            cookieHeader: "tona_app_8667=topsecret",
            transport: .lan
        )
        let client = TonaHTTPClient(pairedSession: paired, urlSession: hardened)

        RedirectMockProtocol.handler = { request in
            XCTAssertFalse(request.httpShouldHandleCookies)
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: 302,
                httpVersion: nil,
                headerFields: ["Location": "https://evil.example/steal"]
            )!
            return (response, Data())
        }

        do {
            _ = try await client.listModels()
            XCTFail("Expected 302 redirect to be rejected")
        } catch let apiError as TonaAPIError {
            XCTAssertEqual(apiError.statusCode, 302)
            XCTAssertEqual(apiError.code, "redirect_blocked")
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        XCTAssertEqual(RedirectMockProtocol.requestedURLs.count, 1)
        XCTAssertFalse(RedirectMockProtocol.requestedURLs.contains(where: { $0.contains("evil.example") }))
    }

    // MARK: - TONA-2026-12-A2-007: Biometric Lock on Cold Launch

    func testColdLaunchBiometricLockPolicy() {
        XCTAssertTrue(
            AppLockPolicy.shouldLockOnColdLaunch(hasExistingSession: true, requireBiometrics: true)
        )
        XCTAssertFalse(
            AppLockPolicy.shouldLockOnColdLaunch(hasExistingSession: true, requireBiometrics: false)
        )
        XCTAssertFalse(
            AppLockPolicy.shouldLockOnColdLaunch(hasExistingSession: false, requireBiometrics: true)
        )
        XCTAssertFalse(
            AppLockPolicy.shouldLockOnColdLaunch(hasExistingSession: true, requireBiometrics: true, isUITesting: true)
        )
    }

    // MARK: - TONA-2026-12-A2-009: Multipart Injection & Strict Path-Segment Escaping

    func testMultipartSanitizationAndStrictPathSegmentEscaping() {
        let dirtyName = "clip.wav\"\r\nX-Injected: yes\r\n/etc/passwd\\test"
        let safeName = TonaHTTPClient.sanitizeMultipartFilename(dirtyName)
        XCTAssertFalse(safeName.contains("\r"))
        XCTAssertFalse(safeName.contains("\n"))
        XCTAssertFalse(safeName.contains("\""))
        XCTAssertFalse(safeName.contains("/"))
        XCTAssertFalse(safeName.contains("\\"))

        XCTAssertEqual(TonaHTTPClient.sanitizeLanguageCode("en"), "en")
        XCTAssertEqual(TonaHTTPClient.sanitizeLanguageCode("de-DE"), "de-DE")
        XCTAssertNil(TonaHTTPClient.sanitizeLanguageCode("en\r\nContent-Type: text/html"))
        XCTAssertNil(TonaHTTPClient.sanitizeLanguageCode("1234"))

        let paired = PairedSession(
            serverName: "Local",
            baseURL: URL(string: "http://192.168.1.50:8667")!,
            cookieHeader: "",
            transport: .lan
        )
        let client = TonaHTTPClient(pairedSession: paired)
        let payload = client.buildMultipartAudio(
            boundary: "Boundary123",
            data: Data([1, 2, 3]),
            filename: dirtyName,
            language: "de\r\nX-Evil: 1"
        )
        let bodyString = String(decoding: payload, as: UTF8.self)
        XCTAssertTrue(bodyString.contains("filename=\"\(safeName)\"\r\n"))
        XCTAssertFalse(bodyString.contains("\r\nX-Injected"))
        XCTAssertFalse(bodyString.contains("X-Evil"))
        XCTAssertFalse(bodyString.contains("name=\"language\""))

        let escaped = TonaHTTPClient.escapePathSegment("../admin?force=1#frag%20")
        XCTAssertFalse(escaped.contains("/"))
        XCTAssertFalse(escaped.contains("?"))
        XCTAssertFalse(escaped.contains("#"))
        XCTAssertTrue(escaped.contains("%2F"))
        XCTAssertTrue(escaped.contains("%3F"))
        XCTAssertTrue(escaped.contains("%23"))
        XCTAssertTrue(escaped.contains("%25"))
    }
}
