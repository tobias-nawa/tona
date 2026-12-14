// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class TonaHTTPClientTests: XCTestCase {
    private final class MockURLProtocol: URLProtocol, @unchecked Sendable {
        static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?

        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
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

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    override func tearDown() {
        MockURLProtocol.handler = nil
        super.tearDown()
    }

    func testPairingSendsGuardHeadersAndExtractsCookie() async throws {
        let sampleCode = String(repeating: "a1", count: 8)
        let link = try PairingURLParser.parse("http://192.168.1.50:8667/#token=\(sampleCode)")
        var capturedRequest: URLRequest?

        MockURLProtocol.handler = { request in
            capturedRequest = request
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: 204,
                httpVersion: nil,
                headerFields: ["Set-Cookie": "tona_app_8667=session999; Path=/; HttpOnly; SameSite=Strict"]
            )!
            return (response, Data())
        }

        let paired = try await TonaHTTPClient.pair(link: link, serverName: "Studio Mac", urlSession: makeMockSession())
        XCTAssertEqual(capturedRequest?.value(forHTTPHeaderField: "X-Tona-App"), "1")
        XCTAssertEqual(capturedRequest?.value(forHTTPHeaderField: "Origin"), "http://192.168.1.50:8667")
        XCTAssertEqual(paired.cookieHeader, "tona_app_8667=session999")
        XCTAssertEqual(paired.serverName, "Studio Mac")
    }

    func testRevokeAllAndDocumentUploadIncludeCookieAndOrigin() async throws {
        let session = PairedSession(
            serverName: "Home Server",
            baseURL: URL(string: "https://tona.ts.net")!,
            cookieHeader: "tona_app_8667=abc123",
            transport: .https
        )
        let client = TonaHTTPClient(pairedSession: session, urlSession: makeMockSession())
        var seenPaths: [String] = []

        MockURLProtocol.handler = { request in
            XCTAssertEqual(request.value(forHTTPHeaderField: "X-Tona-App"), "1")
            XCTAssertEqual(request.value(forHTTPHeaderField: "Cookie"), "tona_app_8667=abc123")
            XCTAssertEqual(request.value(forHTTPHeaderField: "Origin"), "https://tona.ts.net")
            let path = request.url?.path ?? ""
            seenPaths.append(path)
            if path == "/api/sessions/revoke-all" {
                let data = #"{"revoked":3}"#.data(using: .utf8)!
                return (HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!, data)
            }
            let docJSON = #"{"document":{"id":"d1","state":"filed","orig_name":"scan.pdf","title":"Scan","sender":"","doc_type":"invoice","folder":"Inbox","doc_date":"2026-04-11","amount":"10.00","currency":"EUR"}}"#
            return (HTTPURLResponse(url: request.url!, statusCode: 201, httpVersion: nil, headerFields: nil)!, docJSON.data(using: .utf8)!)
        }

        let revoked = try await client.revokeAllSessions()
        XCTAssertEqual(revoked, 3)

        let doc = try await client.uploadDocument(filename: "scan.pdf", data: Data([1, 2, 3]))
        XCTAssertEqual(doc.id, "d1")
        XCTAssertEqual(seenPaths, ["/api/sessions/revoke-all", "/api/documents"])
    }

    func testConcurrent401ResponsesCoalesceIntoSingleRefreshCall() async throws {
        let baseURL = try XCTUnwrap(URL(string: "https://tona.ts.net"))
        let initialSession = PairedSession(
            serverName: "Home Server",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=expired-cookie",
            transport: .https,
            deviceToken: "dev-token-123",
            deviceID: "dev-1",
            deviceName: "Test iPhone"
        )
        let sessionStore = InMemorySessionStore(initial: initialSession)
        let client = TonaHTTPClient(
            pairedSession: initialSession,
            urlSession: makeMockSession(),
            sessionStore: sessionStore
        )
        let counters = RefreshCounterState()

        MockURLProtocol.handler = { request in
            let url = request.url ?? baseURL
            if url.path == "/api/auth" {
                counters.incrementAuth()
                Thread.sleep(forTimeInterval: 0.05)
                let body = #"{"ok":true,"device_id":"dev-1","device_token":"dev-token-456"}"#
                let headers = ["Set-Cookie": "tona_app_8667=fresh-cookie; Path=/; HttpOnly"]
                guard let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: headers) else {
                    throw URLError(.badServerResponse)
                }
                return (response, Data(body.utf8))
            }
            if request.value(forHTTPHeaderField: "Cookie") == "tona_app_8667=fresh-cookie" {
                counters.incrementRetried()
                guard let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil) else {
                    throw URLError(.badServerResponse)
                }
                return (response, Data(#"{"models":[]}"#.utf8))
            }
            guard let unauthorized = HTTPURLResponse(
                url: url,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            ) else {
                throw URLError(.badServerResponse)
            }
            return (unauthorized, Data(#"{"error":"signed_out","message":"Session expired."}"#.utf8))
        }

        let results: [[ModelInfo]] = try await withThrowingTaskGroup(of: [ModelInfo].self) { group in
            for _ in 0..<5 {
                group.addTask { try await client.listModels() }
            }
            var collected: [[ModelInfo]] = []
            for try await models in group {
                collected.append(models)
            }
            return collected
        }

        let counts = counters.snapshot()
        XCTAssertEqual(results.count, 5)
        XCTAssertEqual(counts.authCalls, 1)
        XCTAssertEqual(counts.retriedCalls, 5)
        XCTAssertEqual(client.currentSession.cookieHeader, "tona_app_8667=fresh-cookie")
        XCTAssertEqual(sessionStore.load()?.deviceToken, "dev-token-456")
    }
}

private final class RefreshCounterState: @unchecked Sendable {
    private let lock = NSLock()
    private var authCalls = 0
    private var retriedCalls = 0

    func incrementAuth() {
        lock.lock()
        authCalls += 1
        lock.unlock()
    }

    func incrementRetried() {
        lock.lock()
        retriedCalls += 1
        lock.unlock()
    }

    func snapshot() -> (authCalls: Int, retriedCalls: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (authCalls, retriedCalls)
    }
}
