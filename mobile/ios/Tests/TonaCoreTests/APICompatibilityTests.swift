// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class APICompatibilityTests: XCTestCase {
    private final class AuthMockProtocol: URLProtocol, @unchecked Sendable {
        static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?
        static var seenRequests: [URLRequest] = []

        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            Self.seenRequests.append(request)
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
        AuthMockProtocol.handler = nil
        AuthMockProtocol.seenRequests = []
        super.tearDown()
    }

    private func makeMockSession() -> URLSession {
        TonaHTTPClient.makeHardenedSession(protocolClasses: [AuthMockProtocol.self])
    }

    // MARK: - Compatibility Matrix (All 5 Scenarios)

    func testExactMatchIsCompatible() {
        let server = ServerCompatibilityInfo(
            apiVersion: 1,
            minClientAPI: 1,
            capabilities: ["sync_v1", "device_tokens_v1", "backup_v1"],
            serverVersion: "1.0.0"
        )
        let status = APICompatibility.evaluateCompatibility(server: server)
        XCTAssertEqual(status, .compatible)
    }

    func testNewerServerWithinMinClientIsForwardCompatible() {
        let server = ServerCompatibilityInfo(
            apiVersion: 3,
            minClientAPI: 1,
            capabilities: ["sync_v1", "device_tokens_v1", "backup_v1", "future_v3"],
            serverVersion: "1.4.0"
        )
        let status = APICompatibility.evaluateCompatibility(server: server)
        XCTAssertEqual(status, .compatible)
    }

    func testMissingCapabilitiesReturnsDegraded() {
        let server = ServerCompatibilityInfo(
            apiVersion: 1,
            minClientAPI: 1,
            capabilities: ["sync_v1"],
            serverVersion: "1.0.0"
        )
        let status = APICompatibility.evaluateCompatibility(server: server)
        XCTAssertEqual(status, .degraded(missingCapabilities: ["device_tokens_v1"]))
    }

    func testHigherMinClientAPIReturnsAppUpdateRequired() {
        let server = ServerCompatibilityInfo(
            apiVersion: 3,
            minClientAPI: 2,
            capabilities: ["sync_v1", "device_tokens_v1"],
            serverVersion: "2.0.0"
        )
        let status = APICompatibility.evaluateCompatibility(server: server)
        XCTAssertEqual(status, .appUpdateRequired(minClientAPI: 2))
    }

    func testOlderServerOmittingFieldsReturnsServerUpdateRequired() throws {
        // Legacy server payload without api_version / min_client_api / capabilities.
        let legacyJSON = #"{"lan_enabled":true,"https":false,"base_url":"http://192.168.1.50:8667","public_url":"","active_sessions":1}"#
        let info = try JSONDecoder().decode(DevicesInfo.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(info.apiVersion, 0)
        XCTAssertEqual(info.minClientAPI, 0)
        XCTAssertTrue(info.capabilities.isEmpty)

        let status = APICompatibility.evaluateCompatibility(server: info.compatibilityInfo)
        XCTAssertEqual(status, .serverUpdateRequired(serverVersion: nil, serverAPI: 0))
    }

    func testDecodesModernDevicesInfoWithCapabilities() throws {
        let modernJSON = """
        {
          "lan_enabled": true,
          "https": true,
          "base_url": "https://tona.ts.net",
          "public_url": "https://tona.ts.net",
          "active_sessions": 2,
          "api_version": 1,
          "min_client_api": 1,
          "capabilities": ["sync_v1", "device_tokens_v1", "backup_v1"],
          "version": "0.9.1"
        }
        """
        let info = try JSONDecoder().decode(DevicesInfo.self, from: Data(modernJSON.utf8))
        XCTAssertEqual(info.apiVersion, 1)
        XCTAssertEqual(info.minClientAPI, 1)
        XCTAssertEqual(info.version, "0.9.1")
        XCTAssertEqual(APICompatibility.evaluateCompatibility(server: info.compatibilityInfo), .compatible)
    }

    // MARK: - Persistent Device Token Pairing & Seamless Re-Auth (#710)

    func testPairExchangeStoresPersistentDeviceTokenAndFallbackOnLegacy404() async throws {
        let code = String(repeating: "c3", count: 8)
        let link = try PairingURLParser.parse("http://192.168.1.50:8667/#token=\(code)")

        // 1. Modern server responds to /api/pair/exchange with persistent device_token.
        AuthMockProtocol.handler = { request in
            XCTAssertEqual(request.url?.path, "/api/pair/exchange")
            let body = #"{"ok":true,"device_id":"dev-42","device_token":"tona_dev_persist_999","device_name":"iPhone 17","platform":"ios"}"#
            let resp = HTTPURLResponse(
                url: request.url!,
                statusCode: 200,
                httpVersion: nil,
                headerFields: ["Set-Cookie": "tona_app_8667=cookie1; Path=/; HttpOnly"]
            )!
            return (resp, Data(body.utf8))
        }

        let store = InMemorySessionStore()
        let paired = try await PairingPolicy.pairVerified(
            rawURL: "http://192.168.1.50:8667/#token=\(code)",
            deviceName: "iPhone 17",
            sessionStore: store,
            urlSession: makeMockSession()
        )
        XCTAssertEqual(paired.deviceToken, "tona_dev_persist_999")
        XCTAssertEqual(paired.deviceID, "dev-42")
        XCTAssertEqual(paired.cookieHeader, "tona_app_8667=cookie1")
        XCTAssertEqual(store.load()?.deviceToken, "tona_dev_persist_999")

        // 2. Older server returns 404 on /api/pair/exchange -> falls back cleanly to /api/session.
        AuthMockProtocol.seenRequests = []
        AuthMockProtocol.handler = { request in
            if request.url?.path == "/api/pair/exchange" {
                return (HTTPURLResponse(url: request.url!, statusCode: 404, httpVersion: nil, headerFields: nil)!, Data())
            }
            XCTAssertEqual(request.url?.path, "/api/session")
            let resp = HTTPURLResponse(
                url: request.url!,
                statusCode: 204,
                httpVersion: nil,
                headerFields: ["Set-Cookie": "tona_app_8667=legacyCookie; Path=/; HttpOnly"]
            )!
            return (resp, Data())
        }

        let legacyPaired = try await TonaHTTPClient.pair(link: link, urlSession: makeMockSession())
        XCTAssertEqual(legacyPaired.cookieHeader, "tona_app_8667=legacyCookie")
        XCTAssertNil(legacyPaired.deviceToken)
        XCTAssertEqual(AuthMockProtocol.seenRequests.map { $0.url?.path ?? "" }, ["/api/pair/exchange", "/api/session"])
    }

    func testBearerHeaderAndSilentReauthAfterServerRestart() async throws {
        let initial = PairedSession(
            serverName: "Studio Mac",
            baseURL: URL(string: "http://192.168.1.50:8667")!,
            cookieHeader: "tona_app_8667=stale_before_reboot",
            transport: .lan,
            deviceToken: "tona_dev_secret_token",
            deviceID: "dev-7",
            deviceName: "Tobias iPad"
        )
        let store = InMemorySessionStore(initial: initial)
        let client = TonaHTTPClient(pairedSession: initial, urlSession: makeMockSession(), sessionStore: store)

        var modelsAttempts = 0
        AuthMockProtocol.handler = { request in
            let path = request.url?.path ?? ""
            if path == "/api/models" {
                modelsAttempts += 1
                XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer tona_dev_secret_token")
                if modelsAttempts == 1 {
                    // Simulate 401 from expired session cookie after host restart.
                    let resp = HTTPURLResponse(
                        url: request.url!,
                        statusCode: 401,
                        httpVersion: nil,
                        headerFields: ["Content-Type": "application/json; charset=utf-8"]
                    )!
                    return (resp, Data(#"{"error":"signed_out","message":"Sign in again."}"#.utf8))
                }
                XCTAssertEqual(request.value(forHTTPHeaderField: "Cookie"), "tona_app_8667=fresh_after_reboot")
                let payload = #"{"models":[{"id":"m1","name":"Ornith 1.5","state":"loaded"}]}"#
                return (HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!, Data(payload.utf8))
            }
            if path == "/api/auth" {
                let body = #"{"ok":true,"device_id":"dev-7","device_token":"tona_dev_secret_token","platform":"ios"}"#
                let resp = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: nil,
                    headerFields: ["Set-Cookie": "tona_app_8667=fresh_after_reboot; Path=/; HttpOnly"]
                )!
                return (resp, Data(body.utf8))
            }
            XCTFail("Unexpected path: \(path)")
            return (HTTPURLResponse(url: request.url!, statusCode: 500, httpVersion: nil, headerFields: nil)!, Data())
        }

        let models = try await client.listModels()
        XCTAssertEqual(models.count, 1)
        XCTAssertEqual(models.first?.name, "Ornith 1.5")
        XCTAssertEqual(modelsAttempts, 2)
        XCTAssertEqual(store.load()?.cookieHeader, "tona_app_8667=fresh_after_reboot")
        XCTAssertEqual(store.load()?.deviceToken, "tona_dev_secret_token")
    }
}
