// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Wave7AuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-wave7-audit-\(UUID().uuidString)", isDirectory: true)
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Wave7MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Wave7MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testOnAuthRevokedFiresOnTona401AndNotOn403Or5xx() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let paired = PairedSession(
            serverName: "Studio Mac",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=prod-cookie",
            transport: .lan,
            deviceToken: "prod-device-token",
            deviceID: "dev-prod",
            deviceName: "Work iPhone"
        )
        let sessionStore = InMemorySessionStore(initial: paired)
        let counter = Wave7RevocationCounter()
        let client = TonaHTTPClient(
            pairedSession: paired,
            urlSession: makeMockSession(),
            sessionStore: sessionStore,
            onAuthRevoked: { await counter.increment() }
        )

        // Transient 5xx from /api/auth must keep credentials and must not fire onAuthRevoked.
        Wave7MockURLProtocol.handlerBox.set { request in
            let isAuth = (request.url?.path ?? "") == "/api/auth"
            let code = isAuth ? 503 : 401
            let body = isAuth ? #"{"error":"unavailable"}"# : #"{"error":"signed_out","message":"Sign in again."}"#
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: code,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(body.utf8))
        }
        _ = try? await client.listModels()
        let after503 = await counter.value()
        XCTAssertEqual(after503, 0)
        XCTAssertEqual(sessionStore.load()?.deviceToken, "prod-device-token")

        // Tona JSON 401 from /api/auth must clear stored credentials and fire onAuthRevoked once.
        Wave7MockURLProtocol.handlerBox.set { request in
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"bad_token","message":"Revoked."}"#.utf8))
        }
        _ = try? await client.listModels()
        let after401 = await counter.value()
        XCTAssertEqual(after401, 1)
        XCTAssertNil(sessionStore.load())
        XCTAssertNil(client.currentSession.deviceToken)
        XCTAssertEqual(client.currentSession.cookieHeader, "")

        // Subsequent 401 after credentials are cleared must not re-fire onAuthRevoked.
        _ = try? await client.listModels()
        let afterRepeat = await counter.value()
        XCTAssertEqual(afterRepeat, 1)

        // HTTP 403 from /api/auth must keep credentials and must not fire onAuthRevoked.
        let store403 = InMemorySessionStore(initial: paired)
        let counter403 = Wave7RevocationCounter()
        let client403 = TonaHTTPClient(pairedSession: paired, urlSession: makeMockSession(), sessionStore: store403)
        client403.setOnAuthRevoked { await counter403.increment() }
        Wave7MockURLProtocol.handlerBox.set { request in
            let isAuth = (request.url?.path ?? "") == "/api/auth"
            let code = isAuth ? 403 : 401
            let body = isAuth ? #"{"error":"forbidden","message":"Forbidden."}"# : #"{"error":"signed_out","message":"Sign in again."}"#
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: code,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(body.utf8))
        }
        _ = try? await client403.listModels()
        let after403 = await counter403.value()
        XCTAssertEqual(after403, 0)
        XCTAssertEqual(store403.load()?.deviceToken, "prod-device-token")
    }

    func testAppStateWiresMidSessionRevocationCleanup() throws {
        let root = iosRootURL()
        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        let authCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        let bootstrap = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppBootstrap.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("httpClient.setOnAuthRevoked"))
        XCTAssertTrue(appState.contains("await sync.stopReachabilityMonitoring()"))
        XCTAssertTrue(appState.contains("await sync.attachTransport(nil)"))
        XCTAssertTrue(appState.contains("await auth.clearRevokedSession(offlineStore: offlineStore)"))
        XCTAssertTrue(appState.contains("switchClient(to: demo, isDemo: true)"))
        XCTAssertTrue(appState.contains("auth.showOnboarding = true"))
        XCTAssertTrue(authCoord.contains("public func clearRevokedSession(offlineStore: OfflineWorkspaceStore)"))
        XCTAssertTrue(bootstrap.contains("onAuthRevoked: onAuthRevoked"))
    }

    func testCacheNotePagePreservesPendingOfflineNoteSave() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.seedIfEmpty(
            todos: [],
            notes: [
                CachedNote(
                    path: "ops/runbook.md",
                    name: "Runbook",
                    text: "Server v5",
                    rev: "rev-5",
                    syncRev: 5,
                    contentRev: "rev-5"
                ),
            ],
            documents: [],
            chats: []
        )

        _ = try await store.saveNoteOffline(
            path: "ops/runbook.md",
            name: "Runbook",
            text: "Unsynced offline draft",
            baseRev: "rev-5",
            syncRev: 5
        )
        let pendingBefore = await store.pendingNotePaths()
        XCTAssertTrue(pendingBefore.contains("ops/runbook.md"))

        // Remote fetch arriving while a .noteSave op is queued must not clobber text, rev, or syncRev.
        try await store.cacheNotePage(
            NotePage(
                path: "ops/runbook.md",
                name: "Runbook Renamed",
                text: "Stale server v6",
                rev: "rev-6",
                syncRev: 6
            )
        )
        let cachedOpt = await store.cachedNote(path: "ops/runbook.md")
        let cached = try XCTUnwrap(cachedOpt)
        XCTAssertEqual(cached.text, "Unsynced offline draft")
        XCTAssertEqual(cached.contentRev, "rev-5")
        XCTAssertEqual(cached.rev, "rev-5")
        XCTAssertEqual(cached.syncRev, 5)
        XCTAssertEqual(cached.name, "Runbook Renamed")

        // Clearing a note offline (empty body) must also survive cacheNotePage.
        _ = try await store.saveNoteOffline(
            path: "ops/runbook.md",
            name: "Runbook Renamed",
            text: "",
            baseRev: "rev-5",
            syncRev: 5
        )
        try await store.cacheNotePage(
            NotePage(
                path: "ops/runbook.md",
                name: "Runbook Renamed",
                text: "Server text after clear",
                rev: "rev-7",
                syncRev: 7
            )
        )
        let clearedOpt = await store.cachedNotePage(path: "ops/runbook.md")
        let cleared = try XCTUnwrap(clearedOpt)
        XCTAssertEqual(cleared.text, "")
        XCTAssertEqual(cleared.rev, "rev-5")
        XCTAssertEqual(cleared.syncRev, 5)

        let workspaceSource = try String(
            contentsOf: iosRootURL().appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(workspaceSource.contains("await offlineStore.pendingNotePaths().contains(cleanPath)"))
    }

    func testSearchSendsSupportedKindsAndWorkspaceFiltersRemoteHits() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Studio Mac",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=search-cookie",
            transport: .lan
        )
        let client = TonaHTTPClient(pairedSession: session, urlSession: makeMockSession())
        let capturedURL = Wave7URLBox()

        Wave7MockURLProtocol.handlerBox.set { request in
            capturedURL.set(request.url)
            let body = """
            {
              "hits": [
                {"kind": "note", "src": "ops/plan.md", "title": "Plan", "snippet": "Steps", "score": 1.0},
                {"kind": "document", "src": "doc-1", "title": "Invoice", "snippet": "Tax", "score": 0.9},
                {"kind": "chat", "src": "c-1", "title": "Budget", "snippet": "Q2", "score": 0.8}
              ]
            }
            """
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 200,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json"]
            )!
            return (resp, Data(body.utf8))
        }

        let hits = try await client.search(query: "invoice", limit: 6)
        XCTAssertEqual(hits.map(\.kind), ["note", "document", "chat"])

        let requestURL = try XCTUnwrap(capturedURL.get())
        let components = try XCTUnwrap(URLComponents(url: requestURL, resolvingAgainstBaseURL: false))
        XCTAssertEqual(components.path, "/api/search")
        let queryMap = Dictionary(uniqueKeysWithValues: (components.queryItems ?? []).map { ($0.name, $0.value ?? "") })
        XCTAssertEqual(queryMap["q"], "invoice")
        XCTAssertEqual(queryMap["kinds"], "note,document,chat,todo")
        XCTAssertEqual(queryMap["limit"], "6")

        let workspaceSource = try String(
            contentsOf: iosRootURL().appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(workspaceSource.contains(#"supportedSearchKinds: Set<String> = ["note", "document", "chat", "todo"]"#))
        // Search lives in its own extension file; it also drops local-scope hits.
        let searchSource = try String(
            contentsOf: iosRootURL().appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel+Search.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(searchSource.contains("remoteHits.filter { Self.supportedSearchKinds.contains($0.kind)"))
    }
}

private actor Wave7RevocationCounter {
    private var count: Int = 0

    func increment() {
        count += 1
    }

    func value() -> Int {
        count
    }
}

private final class Wave7URLBox: @unchecked Sendable {
    private let lock = NSLock()
    private var url: URL?

    func set(_ newURL: URL?) {
        lock.lock()
        url = newURL
        lock.unlock()
    }

    func get() -> URL? {
        lock.lock()
        defer { lock.unlock() }
        return url
    }
}

private final class Wave7HandlerBox: @unchecked Sendable {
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

private final class Wave7MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Wave7HandlerBox()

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
