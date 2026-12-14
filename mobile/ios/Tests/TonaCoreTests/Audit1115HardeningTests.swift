// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1115HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1115-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1115MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1115MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testTransientAuthRefreshFailuresThrowAndPreserveSession() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Studio Mac",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=stale-cookie",
            transport: .lan,
            deviceToken: "dev-tok-1115",
            deviceID: "dev-1115"
        )
        let sessionStore = InMemorySessionStore(initial: session)
        let revokedCounter = Audit1115Counter()
        let client = TonaHTTPClient(
            pairedSession: session,
            urlSession: makeMockSession(),
            sessionStore: sessionStore,
            onAuthRevoked: { await revokedCounter.increment() }
        )

        // 1. Network timeout during silent /api/auth refresh throws URLError instead of returning false.
        Audit1115MockURLProtocol.handlerBox.set { request in
            if request.url?.path == "/api/auth" {
                throw URLError(.timedOut)
            }
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"signed_out","message":"Session expired."}"#.utf8))
        }
        do {
            _ = try await client.verifySession()
            XCTFail("Expected URLError on timed-out /api/auth refresh")
        } catch let urlError as URLError {
            XCTAssertEqual(urlError.code, .timedOut)
        }
        XCTAssertEqual(sessionStore.load()?.deviceToken, "dev-tok-1115")

        // 2. Captive-portal 302 and transient 429/503 from /api/auth throw TonaAPIError and preserve session.
        for status in [302, 429, 503] {
            Audit1115MockURLProtocol.handlerBox.set { request in
                if request.url?.path == "/api/auth" {
                    let headers = status == 302 ? ["Location": "http://captive.local/login"] : nil
                    let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: status, httpVersion: nil, headerFields: headers)!
                    return (resp, Data(#"{"error":"transient"}"#.utf8))
                }
                let resp = HTTPURLResponse(
                    url: request.url ?? baseURL,
                    statusCode: 401,
                    httpVersion: nil,
                    headerFields: ["Content-Type": "application/json; charset=utf-8"]
                )!
                return (resp, Data(#"{"error":"signed_out","message":"Session expired."}"#.utf8))
            }
            do {
                _ = try await client.verifySession()
                XCTFail("Expected HTTP \(status) from /api/auth to throw instead of returning false")
            } catch let apiError as TonaAPIError {
                XCTAssertEqual(apiError.statusCode, status)
                if status == 302 {
                    XCTAssertEqual(apiError.code, "redirect_blocked")
                }
            }
            XCTAssertEqual(sessionStore.load()?.deviceToken, "dev-tok-1115")
        }
        let revokesBeforeGenuine = await revokedCounter.value()
        XCTAssertEqual(revokesBeforeGenuine, 0)

        // 3. Genuine Tona JSON 401 from /api/auth still revokes, clears store, fires callback, and returns false.
        Audit1115MockURLProtocol.handlerBox.set { request in
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"bad_token","message":"Revoked."}"#.utf8))
        }
        let verified = try await client.verifySession()
        XCTAssertFalse(verified)
        XCTAssertNil(sessionStore.load())
        let revokesAfterGenuine = await revokedCounter.value()
        XCTAssertEqual(revokesAfterGenuine, 1)
    }

    func testShareUploadEnqueuesOfflineWhenSilentAuthRefreshHits503() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Studio Mac",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=stale-cookie",
            transport: .lan,
            deviceToken: "dev-tok-share",
            deviceID: "dev-share"
        )
        let sessionStore = InMemorySessionStore(initial: session)
        let offlineStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await offlineStore.seedIfEmpty(
            todos: [TodoItem(id: "t-keep", title: "Keep offline task")],
            notes: [],
            documents: [],
            chats: []
        )
        let client = TonaHTTPClient(
            pairedSession: session,
            urlSession: makeMockSession(),
            sessionStore: sessionStore
        )

        Audit1115MockURLProtocol.handlerBox.set { request in
            let isAuth = request.url?.path == "/api/auth"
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

        let stagedURL = dir.appendingPathComponent("receipt.pdf")
        try Data("%PDF-1.7".utf8).write(to: stagedURL)
        let summary = await ShareUploadPolicy.processBatch(
            items: [ShareUploadBatchItem(fileURL: stagedURL, filename: "receipt.pdf", mimeType: "application/pdf")],
            unauthorizedMessage: "Revoked",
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
        let remainingTodos = await offlineStore.activeTodos()
        XCTAssertEqual(remainingTodos.map(\.id), ["t-keep"])
    }

    func testDetachedClientDuringSilentRefreshThrowsCancellationAndCASProtectsServerB() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let urlA = try XCTUnwrap(URL(string: "http://192.168.1.10:8667"))
        let urlB = try XCTUnwrap(URL(string: "http://192.168.1.20:8667"))
        let sessionA = PairedSession(
            serverName: "Server A",
            baseURL: urlA,
            cookieHeader: "tona_app_8667=cookie-a",
            transport: .lan,
            deviceToken: "tok-a",
            deviceID: "dev-a"
        )
        let sessionB = PairedSession(
            serverName: "Server B",
            baseURL: urlB,
            cookieHeader: "tona_app_8667=cookie-b",
            transport: .lan,
            deviceToken: "tok-b",
            deviceID: "dev-b"
        )
        let storeA = InMemorySessionStore(initial: sessionA)
        let revokedCounter = Audit1115Counter()
        let clientA = TonaHTTPClient(
            pairedSession: sessionA,
            urlSession: makeMockSession(),
            sessionStore: storeA,
            onAuthRevoked: { await revokedCounter.increment() }
        )

        Audit1115MockURLProtocol.handlerBox.set { request in
            if request.url?.path == "/api/auth" {
                clientA.detach(invalidateSession: false)
            }
            let resp = HTTPURLResponse(
                url: request.url ?? urlA,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"bad_token","message":"Revoked."}"#.utf8))
        }
        do {
            _ = try await clientA.verifySession()
            XCTFail("Expected CancellationError when client detaches during silent refresh")
        } catch is CancellationError {
            // Expected: detached client must never return false and trigger revocation.
        }
        XCTAssertEqual(storeA.load()?.deviceID, "dev-a")
        let revokedCount = await revokedCounter.value()
        XCTAssertEqual(revokedCount, 0)

        // PairingPolicy.clearSessionAndWorkspaceIfMatching protects Server B from stale Server A clears.
        let offlineStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await offlineStore.seedIfEmpty(
            todos: [TodoItem(id: "t-b", title: "Server B task")],
            notes: [],
            documents: [],
            chats: []
        )
        let storeB = InMemorySessionStore(initial: sessionB)
        let clearedWrong = await PairingPolicy.clearSessionAndWorkspaceIfMatching(
            sessionStore: storeB,
            offlineStore: offlineStore,
            expectedBaseURL: urlA.absoluteString,
            expectedDeviceID: "dev-a"
        )
        XCTAssertFalse(clearedWrong)
        XCTAssertEqual(storeB.load()?.serverName, "Server B")
        let todosAfterMismatch = await offlineStore.activeTodos()
        XCTAssertEqual(todosAfterMismatch.map(\.id), ["t-b"])

        let clearedRight = await PairingPolicy.clearSessionAndWorkspaceIfMatching(
            sessionStore: storeB,
            offlineStore: offlineStore,
            expectedBaseURL: urlB.absoluteString,
            expectedDeviceID: "dev-b"
        )
        XCTAssertTrue(clearedRight)
        XCTAssertNil(storeB.load())
        let todosAfterMatch = await offlineStore.activeTodos()
        XCTAssertTrue(todosAfterMatch.isEmpty)
    }

    func testSyncEngineRunsQueuedResyncForNewServerAfterCancelledPriorSync() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let serverATransport = Audit1115CancellingTransport()
        let serverBTransport = MockSyncTransport()
        let engine = SyncEngine(store: store, transport: serverATransport, initialOffline: false)

        _ = try await store.createTodoOffline(title: "Server A outgoing task")
        let serverASyncTask = Task {
            await engine.syncNow()
        }

        await serverATransport.waitUntilPushStarted()

        // Switch host while Server A's push is suspended, then enqueue Server B's initial sync.
        try await store.reset()
        _ = try await store.createTodoOffline(title: "Server B fresh task")
        await engine.setTransport(serverBTransport)
        let queuedSnap = await engine.syncNow()
        XCTAssertEqual(queuedSnap.syncState, .syncing)

        // Unwind Server A's cancelled request; Server B's queued resync must still execute.
        await serverATransport.releaseWithCancellation()
        let finalSnap = await serverASyncTask.value

        XCTAssertEqual(finalSnap.syncState, .synced)
        XCTAssertEqual(finalSnap.pendingOpsCount, 0)
        let serverBPushCalls = await serverBTransport.pushCallCount
        let serverBPullCalls = await serverBTransport.pullCallCount
        XCTAssertEqual(serverBPushCalls, 1)
        XCTAssertEqual(serverBPullCalls, 1)
        let serverBTodos = await serverBTransport.currentServerTodos()
        XCTAssertEqual(serverBTodos.map(\.title), ["Server B fresh task"])
    }

    func testAudit1115TonaAppAndSSEHardeningInvariants() throws {
        let root = iosRootURL()

        let sseSource = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaCore/Networking/TonaHTTPClient+SSE.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(sseSource.contains("case let .transientFailure(refreshError):"))
        XCTAssertTrue(sseSource.contains("case .detached:"))
        XCTAssertTrue(sseSource.contains("case .revoked:"))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        let bootstrapStart = try XCTUnwrap(appState.range(of: "public func bootstrap() async"))
        let bootstrapEnd = try XCTUnwrap(
            appState.range(of: "public func handleSceneActive() async", range: bootstrapStart.upperBound..<appState.endIndex)
        )
        let bootstrapSlice = String(appState[bootstrapStart.lowerBound..<bootstrapEnd.lowerBound])
        XCTAssertTrue(bootstrapSlice.contains("let token = sessionTransitionToken"))
        XCTAssertGreaterThanOrEqual(
            bootstrapSlice.components(separatedBy: "guard sessionTransitionToken == token else { return }").count - 1,
            6
        )
        XCTAssertTrue(bootstrapSlice.contains("shouldCommit:"))

        let authCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(authCoord.contains("shouldCommit: @MainActor () -> Bool = { true }"))
        XCTAssertTrue(authCoord.contains("PairingPolicy.clearSessionAndWorkspaceIfMatching("))
        XCTAssertTrue(authCoord.contains("sessionStore.clearIfMatching("))

        let syncCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/SyncCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(syncCoord.contains("shouldCommit: @MainActor () -> Bool = { true }"))
        let fetchRange = try XCTUnwrap(syncCoord.range(of: "client.fetchDevicesInfo()"))
        let afterFetch = String(syncCoord[fetchRange.upperBound...])
        let commitRange = try XCTUnwrap(afterFetch.range(of: "guard shouldCommit() else { return }"))
        let assignRange = try XCTUnwrap(afterFetch.range(of: "serverDevicesInfo = info"))
        XCTAssertLessThan(commitRange.lowerBound, assignRange.lowerBound)

        let chatVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertGreaterThanOrEqual(
            chatVM.components(separatedBy: "offlineStore.evictChat(id:").count - 1,
            6
        )
        XCTAssertGreaterThanOrEqual(
            chatVM.components(separatedBy: "apiError.statusCode == 403 || apiError.statusCode == 404").count - 1,
            3
        )

        let chatView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Chat/ChatView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(chatView.contains("if let errorMessage = chatVM.errorMessage"))
        XCTAssertTrue(chatView.contains("InlineErrorBanner("))
        XCTAssertTrue(chatView.contains("accessibilityID: \"chat.errorBanner\""))
        XCTAssertTrue(chatView.contains("chatVM.errorMessage = nil"))
        XCTAssertTrue(chatView.contains("appState.t(\"common.dismiss\")"))

        let components = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Theme/TonaComponents.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(components.contains("public struct InlineErrorBanner: View"))
    }
}

private actor Audit1115Counter {
    private var count: Int = 0
    func increment() { count += 1 }
    func value() -> Int { count }
}

private actor Audit1115CancellingTransport: SyncTransportProtocol {
    private var pushStarted = false
    private var pushReleased = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private var gate: CheckedContinuation<Void, Never>?

    func waitUntilPushStarted() async {
        if pushStarted { return }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    func releaseWithCancellation() {
        pushReleased = true
        gate?.resume()
        gate = nil
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        pushStarted = true
        let pendingWaiters = waiters
        waiters = []
        for waiter in pendingWaiters {
            waiter.resume()
        }
        if !pushReleased {
            await withCheckedContinuation { continuation in
                gate = continuation
            }
        }
        throw CancellationError()
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        throw CancellationError()
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        throw CancellationError()
    }
}

private final class Audit1115HandlerBox: @unchecked Sendable {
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

private final class Audit1115MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1115HandlerBox()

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
