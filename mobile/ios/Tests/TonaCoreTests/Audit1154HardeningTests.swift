// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1154HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1154-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1154MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1154MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testStrictTonaJSON401RevocationHelperRejects403AndNonTona401() throws {
        let url = try XCTUnwrap(URL(string: "http://192.168.1.50:8667/api/session"))
        let jsonHeaders = ["Content-Type": "application/json; charset=utf-8"]

        for code in ["signed_out", "bad_token"] {
            let resp = HTTPURLResponse(url: url, statusCode: 401, httpVersion: nil, headerFields: jsonHeaders)!
            let body = Data(#"{"error":"\#(code)","message":"Revoked"}"#.utf8)
            XCTAssertTrue(TonaAPIError.isServerAuthRevocation(statusCode: 401, response: resp, data: body))
            let decoded = TonaAPIError.decode(statusCode: 401, response: resp, data: body)
            XCTAssertTrue(decoded.isServerAuthRevocation)
            XCTAssertEqual(decoded.code, code)
        }

        let problemResp = HTTPURLResponse(
            url: url,
            statusCode: 401,
            httpVersion: nil,
            headerFields: ["Content-Type": "application/problem+json"]
        )!
        XCTAssertTrue(
            TonaAPIError.isServerAuthRevocation(
                statusCode: 401,
                response: problemResp,
                data: Data(#"{"error":"signed_out"}"#.utf8)
            )
        )

        let nonRevocationCases: [(Int, [String: String]?, String)] = [
            (403, jsonHeaders, #"{"error":"signed_out","message":"Forbidden"}"#),
            (403, jsonHeaders, #"{"error":"forbidden","message":"Origin rejected"}"#),
            (401, ["Content-Type": "text/html"], "<html><body>Captive portal login</body></html>"),
            (401, ["Content-Type": "text/plain"], #"{"error":"signed_out"}"#),
            (401, nil, #"{"error":"signed_out"}"#),
            (401, ["WWW-Authenticate": "Basic realm=\"Router\""], ""),
            (401, jsonHeaders, #"{"error":"unauthorized","message":"Foreign LAN host"}"#),
            (401, jsonHeaders, "not valid json"),
        ]
        for (status, headers, rawBody) in nonRevocationCases {
            let resp = HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: headers)!
            let data = Data(rawBody.utf8)
            XCTAssertFalse(
                TonaAPIError.isServerAuthRevocation(statusCode: status, response: resp, data: data),
                "Must not treat status=\(status) headers=\(String(describing: headers)) body=\(rawBody) as revocation"
            )
            let decoded = TonaAPIError.decode(statusCode: status, response: resp, data: data)
            XCTAssertFalse(decoded.isServerAuthRevocation)
        }
    }

    func testNonTona401And403PreserveKeychainAndNeverFireRevocation() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let paired = PairedSession(
            serverName: "Home Host",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=cookie-1",
            transport: .lan,
            deviceToken: "dev-tok-1154",
            deviceID: "dev-1154"
        )
        let store = InMemorySessionStore(initial: paired)
        let counter = Audit1154Counter()
        let client = TonaHTTPClient(
            pairedSession: paired,
            urlSession: makeMockSession(),
            sessionStore: store,
            onAuthRevoked: { await counter.increment() }
        )

        let hostileResponses: [(Int, [String: String]?, String)] = [
            (403, ["Content-Type": "application/json"], #"{"error":"forbidden","message":"WAF block"}"#),
            (401, ["Content-Type": "text/html"], "<html>Wi-Fi login</html>"),
            (401, ["WWW-Authenticate": "Basic realm=\"NAS\""], "Unauthorized"),
            (401, ["Content-Type": "application/json"], #"{"error":"invalid_key","message":"Wrong host"}"#),
        ]
        for (status, headers, body) in hostileResponses {
            Audit1154MockURLProtocol.handlerBox.set { request in
                let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: status, httpVersion: nil, headerFields: headers)!
                return (resp, Data(body.utf8))
            }
            do {
                _ = try await client.verifySession()
                XCTFail("Expected status \(status) to throw TonaAPIError")
            } catch let apiError as TonaAPIError {
                XCTAssertEqual(apiError.statusCode, status)
                XCTAssertFalse(apiError.isServerAuthRevocation)
            }
            XCTAssertEqual(store.load()?.deviceToken, "dev-tok-1154")
        }

        // Tokenless / legacy cookie client also ignores non-Tona 401 without wiping credentials.
        let legacy = PairedSession(serverName: "Legacy", baseURL: baseURL, cookieHeader: "tona_app_8667=legacy", transport: .lan)
        let legacyStore = InMemorySessionStore(initial: legacy)
        let legacyClient = TonaHTTPClient(
            pairedSession: legacy,
            urlSession: makeMockSession(),
            sessionStore: legacyStore,
            onAuthRevoked: { await counter.increment() }
        )
        Audit1154MockURLProtocol.handlerBox.set { request in
            let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: 401, httpVersion: nil, headerFields: ["Content-Type": "text/html"])!
            return (resp, Data("<html>Captive portal</html>".utf8))
        }
        _ = try? await legacyClient.listModels()
        XCTAssertEqual(legacyStore.load()?.cookieHeader, "tona_app_8667=legacy")

        let revokeCount = await counter.value()
        XCTAssertEqual(revokeCount, 0)
    }

    func testShareUploadPolicySpoolsOfflineOn403AndCaptivePortal401() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Home Host",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=ok",
            transport: .lan,
            deviceToken: "dev-tok-share",
            deviceID: "dev-share"
        )
        let sessionStore = InMemorySessionStore(initial: session)
        let offlineStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await offlineStore.seedIfEmpty(
            todos: [TodoItem(id: "t-keep", title: "Keep local task")],
            notes: [],
            documents: [],
            chats: []
        )
        let client = TonaHTTPClient(
            pairedSession: session,
            urlSession: makeMockSession(),
            sessionStore: sessionStore
        )

        let nonRevocationCases: [(String, Int, [String: String]?, String)] = [
            ("waf-403.pdf", 403, ["Content-Type": "application/json"], #"{"error":"forbidden","message":"Origin blocked"}"#),
            ("portal-401.pdf", 401, ["Content-Type": "text/html"], "<html>Sign in to hotel Wi-Fi</html>"),
        ]
        for (filename, status, headers, body) in nonRevocationCases {
            Audit1154MockURLProtocol.handlerBox.set { request in
                let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: status, httpVersion: nil, headerFields: headers)!
                return (resp, Data(body.utf8))
            }
            let stagedURL = dir.appendingPathComponent(filename)
            try Data("%PDF-1.7".utf8).write(to: stagedURL)
            let summary = await ShareUploadPolicy.processBatch(
                items: [ShareUploadBatchItem(fileURL: stagedURL, filename: filename, mimeType: "application/pdf")],
                unauthorizedMessage: "Re-pair required",
                baseDirectory: dir,
                offlineStore: offlineStore,
                sessionStore: sessionStore,
                expectedSession: session
            ) { item in
                let data = try Data(contentsOf: item.fileURL)
                return try await client.uploadDocument(filename: item.filename, data: data)
            }
            XCTAssertFalse(summary.authRevoked)
            XCTAssertEqual(summary.queuedCount, 1)
            XCTAssertEqual(sessionStore.load()?.deviceToken, "dev-tok-share")
        }

        let todosAfter = await offlineStore.activeTodos()
        XCTAssertEqual(todosAfter.map(\.id), ["t-keep"])
        let drained = try await offlineStore.drainShareInbox(
            expectedOrigin: "http://192.168.1.50:8667",
            expectedDeviceID: "dev-share"
        )
        XCTAssertEqual(Set(drained.map(\.filename)), Set(["waf-403.pdf", "portal-401.pdf"]))
    }

    func testRevocationFiresOnAuthRevokedWhenShareExtensionAlreadyClearedKeychain() async throws {
        let urlA = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let urlB = try XCTUnwrap(URL(string: "http://192.168.1.60:8667"))
        let sessionA = PairedSession(
            serverName: "Host A",
            baseURL: urlA,
            cookieHeader: "tona_app_8667=stale",
            transport: .lan,
            deviceToken: "tok-a",
            deviceID: "dev-a"
        )
        let sessionB = PairedSession(
            serverName: "Host B",
            baseURL: urlB,
            cookieHeader: "tona_app_8667=live-b",
            transport: .lan,
            deviceToken: "tok-b",
            deviceID: "dev-b"
        )

        Audit1154MockURLProtocol.handlerBox.set { request in
            let code = request.url?.path == "/api/auth" ? "bad_token" : "signed_out"
            let resp = HTTPURLResponse(
                url: request.url ?? urlA,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"\#(code)","message":"Revoked."}"#.utf8))
        }

        // 1. Keychain already emptied by Share Extension: device-token client must still fire onAuthRevoked once.
        let emptyStore = InMemorySessionStore(initial: nil)
        let deviceCounter = Audit1154Counter()
        let deviceClient = TonaHTTPClient(
            pairedSession: sessionA,
            urlSession: makeMockSession(),
            sessionStore: emptyStore,
            onAuthRevoked: { await deviceCounter.increment() }
        )
        _ = try? await deviceClient.listModels()
        _ = try? await deviceClient.listModels()
        let deviceRevokes = await deviceCounter.value()
        XCTAssertEqual(deviceRevokes, 1)

        // 2. Keychain already emptied by Share Extension: legacy cookie client must still fire onAuthRevoked once.
        let legacySession = PairedSession(serverName: "Host A", baseURL: urlA, cookieHeader: "tona_app_8667=old", transport: .lan)
        let legacyCounter = Audit1154Counter()
        let legacyClient = TonaHTTPClient(
            pairedSession: legacySession,
            urlSession: makeMockSession(),
            sessionStore: emptyStore,
            onAuthRevoked: { await legacyCounter.increment() }
        )
        _ = try? await legacyClient.listModels()
        let legacyRevokes = await legacyCounter.value()
        XCTAssertEqual(legacyRevokes, 1)

        // 3. Keychain holds newer Server B: stale Server A client must NOT fire onAuthRevoked.
        let storeB = InMemorySessionStore(initial: sessionB)
        let staleCounter = Audit1154Counter()
        let staleClient = TonaHTTPClient(
            pairedSession: sessionA,
            urlSession: makeMockSession(),
            sessionStore: storeB,
            onAuthRevoked: { await staleCounter.increment() }
        )
        _ = try? await staleClient.listModels()
        let staleRevokes = await staleCounter.value()
        XCTAssertEqual(staleRevokes, 0)
        XCTAssertEqual(storeB.load()?.serverName, "Host B")
    }

    func testSyncEngineIgnoresCancellationErrorsWithoutSurfacingRedBanner() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let cancelTransport = Audit1154FailingTransport(error: CancellationError())
        let engine = SyncEngine(store: store, transport: cancelTransport, initialOffline: false)

        let cancelSnap = await engine.syncNow()
        XCTAssertEqual(cancelSnap.syncState, .synced)

        await engine.setTransport(Audit1154FailingTransport(error: URLError(.cancelled)))
        let urlCancelSnap = await engine.syncNow()
        XCTAssertEqual(urlCancelSnap.syncState, .synced)

        _ = try await store.queueUpload(filename: "scan.pdf", data: Data("%PDF-1.7".utf8))
        let uploadCancelSnap = await engine.syncNow()
        XCTAssertEqual(uploadCancelSnap.syncState, .synced)
        let uploadsAfterCancel = await store.pendingUploads()
        XCTAssertEqual(uploadsAfterCancel.count, 1)
        XCTAssertNil(uploadsAfterCancel.first?.lastError)

        await engine.setTransport(Audit1154FailingTransport(error: URLError(.timedOut)))
        let timeoutSnap = await engine.syncNow()
        if case .error = timeoutSnap.syncState {
            // Expected non-cancellation network error to surface.
        } else {
            XCTFail("Expected URLError(.timedOut) to surface .error state, got \(timeoutSnap.syncState)")
        }
    }

    func testBiometricUnlockLifecycleFailClosedAndServerSwitchUXInvariants() throws {
        let root = iosRootURL()

        let rootShell = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/RootShellView.swift"), encoding: .utf8)
        let bodyStart = try XCTUnwrap(rootShell.range(of: "public var body: some View"))
        let helperStart = try XCTUnwrap(rootShell.range(of: "private func unlockedShell"))
        let overlayStart = try XCTUnwrap(rootShell.range(of: "private func biometricLockOverlay"))
        let bodySlice = String(rootShell[bodyStart.lowerBound..<helperStart.lowerBound])
        let overlaySlice = String(rootShell[overlayStart.lowerBound...])
        XCTAssertTrue(bodySlice.contains(".task(id: scenePhase)"))
        XCTAssertFalse(overlaySlice.contains(".task(id: scenePhase)"))

        let appState = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"), encoding: .utf8)
        XCTAssertTrue(appState.contains("private var postUnlockTask: Task<Void, Never>?"))
        XCTAssertTrue(appState.contains("postUnlockTask = Task { @MainActor [weak self] in"))
        XCTAssertTrue(appState.contains("public var canDismissOnboarding: Bool"))
        XCTAssertTrue(appState.contains("public var hasActivePairedSession: Bool"))
        XCTAssertTrue(appState.contains("public func dismissOnboarding()"))

        let lockMgr = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Services/BiometricLockManager.swift"), encoding: .utf8)
        let canEvalStart = try XCTUnwrap(lockMgr.range(of: "guard context.canEvaluatePolicy("))
        let doStart = try XCTUnwrap(lockMgr.range(of: "do {", range: canEvalStart.upperBound..<lockMgr.endIndex))
        let canEvalSlice = String(lockMgr[canEvalStart.lowerBound..<doStart.lowerBound])
        XCTAssertTrue(canEvalSlice.contains("laError.code == .passcodeNotSet"))
        XCTAssertTrue(canEvalSlice.contains("lastError = error?.localizedDescription"))
        XCTAssertTrue(canEvalSlice.contains("return false"))

        let authCoord = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"), encoding: .utf8)
        XCTAssertTrue(authCoord.contains("var hasActiveDemoSession: Bool = false"))
        XCTAssertTrue(authCoord.contains("public var canDismissOnboarding: Bool"))
        XCTAssertTrue(authCoord.contains("public var hasActivePairedSession: Bool"))
        XCTAssertTrue(authCoord.contains("public func dismissOnboarding()"))

        let onboarding = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Onboarding/OnboardingView.swift"), encoding: .utf8)
        XCTAssertTrue(onboarding.contains("if appState.canDismissOnboarding"))
        XCTAssertTrue(onboarding.contains("appState.dismissOnboarding()"))
        XCTAssertTrue(onboarding.contains("onboarding.cancelButton"))
        XCTAssertTrue(onboarding.contains("if appState.hasActivePairedSession"))
        XCTAssertTrue(onboarding.contains("showDemoWipeAlert = true"))
        XCTAssertTrue(onboarding.contains("onboarding.demoWipeTitle"))
        XCTAssertTrue(onboarding.contains("onboarding.demoWipeMessage"))
        XCTAssertTrue(onboarding.contains("onboarding.demoWipeConfirm"))

        let enMsg = L10n.t("onboarding.demoWipeMessage", language: .en, args: ["host": "192.168.1.50:8667"])
        let deMsg = L10n.t("onboarding.demoWipeMessage", language: .de, args: ["host": "192.168.1.50:8667"])
        XCTAssertTrue(enMsg.contains("192.168.1.50:8667"))
        XCTAssertTrue(deMsg.contains("192.168.1.50:8667"))
    }
}

private actor Audit1154Counter {
    private var count: Int = 0
    func increment() { count += 1 }
    func value() -> Int { count }
}

private final class Audit1154FailingTransport: SyncTransportProtocol, Sendable {
    private let error: Error

    init(error: Error) {
        self.error = error
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        throw error
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        throw error
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        throw error
    }
}

private final class Audit1154HandlerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?

    func set(_ newHandler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?) {
        lock.lock()
        handler = newHandler
        lock.unlock()
    }

    func get() -> (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))? {
        lock.lock()
        defer { lock.unlock() }
        return handler
    }
}

private final class Audit1154MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1154HandlerBox()

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handlerBox.get() else {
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
