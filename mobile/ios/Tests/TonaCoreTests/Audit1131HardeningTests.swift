// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1131HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1131-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1131MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1131MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testTokenlessOpenLAN401RevokesOnceClearsStoreAndPreservesCAS() async throws {
        let urlA = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let urlB = try XCTUnwrap(URL(string: "http://192.168.1.60:8667"))
        let tokenlessA = PairedSession(
            serverName: "Open LAN Host",
            baseURL: urlA,
            cookieHeader: "",
            transport: .lan,
            deviceToken: nil,
            deviceID: nil
        )
        let storeA = InMemorySessionStore(initial: tokenlessA)
        let revokeCounter = Audit1131Counter()
        let clientA = TonaHTTPClient(
            pairedSession: tokenlessA,
            urlSession: makeMockSession(),
            sessionStore: storeA,
            onAuthRevoked: { await revokeCounter.increment() }
        )

        Audit1131MockURLProtocol.handlerBox.set { request in
            let resp = HTTPURLResponse(
                url: request.url ?? urlA,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"signed_out","message":"Sign in again."}"#.utf8))
        }

        // Concurrent 401 responses on a tokenless open-LAN session must clear Keychain and fire onAuthRevoked once.
        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<3 {
                group.addTask {
                    _ = try? await clientA.listModels()
                }
            }
        }
        XCTAssertNil(storeA.load())
        let countAfterConcurrent = await revokeCounter.value()
        XCTAssertEqual(countAfterConcurrent, 1)

        // Repeat 401 on the already-revoked client must be idempotent and never re-fire.
        _ = try? await clientA.listModels()
        let countAfterRepeat = await revokeCounter.value()
        XCTAssertEqual(countAfterRepeat, 1)

        // Tokenless client with only onAuthRevoked (no sessionStore) still fires once and stays idempotent.
        let callbackOnlyCounter = Audit1131Counter()
        let callbackOnlyClient = TonaHTTPClient(
            pairedSession: tokenlessA,
            urlSession: makeMockSession(),
            sessionStore: nil,
            onAuthRevoked: { await callbackOnlyCounter.increment() }
        )
        _ = try? await callbackOnlyClient.listModels()
        _ = try? await callbackOnlyClient.listModels()
        let callbackOnlyCount = await callbackOnlyCounter.value()
        XCTAssertEqual(callbackOnlyCount, 1)

        // Stale tokenless Server A client must not clear a newer Server B or device-paired session (CAS).
        let sessionB = PairedSession(
            serverName: "Server B",
            baseURL: urlB,
            cookieHeader: "tona_app_8667=b",
            transport: .lan,
            deviceToken: "tok-b",
            deviceID: "dev-b"
        )
        let storeB = InMemorySessionStore(initial: sessionB)
        let staleCounter = Audit1131Counter()
        let staleClient = TonaHTTPClient(
            pairedSession: tokenlessA,
            urlSession: makeMockSession(),
            sessionStore: storeB,
            onAuthRevoked: { await staleCounter.increment() }
        )
        _ = try? await staleClient.listModels()
        XCTAssertEqual(storeB.load()?.serverName, "Server B")
        let staleCount = await staleCounter.value()
        XCTAssertEqual(staleCount, 0)

        // Temporary PairingPolicy.verifyPairing probe client (no store or handler) remains a clean fail-closed probe.
        do {
            _ = try await PairingPolicy.verifyPairing(rawURL: urlA.absoluteString, urlSession: makeMockSession())
            XCTFail("Expected tokenless verifyPairing against 401 host to throw unverifiedSession")
        } catch let error as PairingURLError {
            XCTAssertEqual(error, .unverifiedSession)
        }
    }

    func testConcurrentQueueDocumentUploadAwaitsNeedsResyncAndReturnsUploadedDocument() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let transport = Audit1131DelayedPullTransport()
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        let firstSyncTask = Task {
            await engine.syncNow()
        }
        await transport.waitUntilFirstPullStarted()

        // Pass 1 is now blocked inside pullSyncDelta (past flushPendingUploads). Queue a new upload concurrently.
        let uploadTask = Task {
            try await engine.queueDocumentUpload(
                filename: "scan-concurrent.pdf",
                data: Data("%PDF-1.7-concurrent".utf8)
            )
        }

        // Wait deterministically until queueDocumentUpload enters syncNow(waitIfInFlight: true) waiter list.
        var waiterRegistered = false
        let uploadWaitDeadline = ProcessInfo.processInfo.systemUptime + 10.0
        while ProcessInfo.processInfo.systemUptime < uploadWaitDeadline {
            let waiterCount = await engine.syncCompletionWaiters.count
            if waiterCount > 0 {
                waiterRegistered = true
                break
            }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTAssertTrue(waiterRegistered, "queueDocumentUpload must await the active + needsResync cycle")

        await transport.releaseFirstPull()
        let uploadOutcome = try await uploadTask.value
        let syncSnap = await firstSyncTask.value

        XCTAssertEqual(syncSnap.syncState, .synced)
        XCTAssertEqual(uploadOutcome.uploadedDocument?.origName, "scan-concurrent.pdf")
        XCTAssertEqual(uploadOutcome.uploadedDocument?.id, "doc-uploaded-1")
        let uploadedNames = await transport.uploadedFilenames
        XCTAssertEqual(uploadedNames, ["scan-concurrent.pdf"])
        let remainingUploads = await store.pendingUploads()
        XCTAssertTrue(remainingUploads.isEmpty)
        let leftoverWaiters = await engine.syncCompletionWaiters.count
        XCTAssertEqual(leftoverWaiters, 0)
    }

    func testWaitIfInFlightResumesWaitersEvenWhenActiveSyncThrows() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let transport = Audit1131DelayedPullTransport(failFirstPull: true)
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        let firstSyncTask = Task {
            await engine.syncNow()
        }
        await transport.waitUntilFirstPullStarted()

        let waitingTask = Task {
            await engine.syncNow(waitIfInFlight: true)
        }
        var waiterRegistered = false
        let waiterDeadline = ProcessInfo.processInfo.systemUptime + 10.0
        while ProcessInfo.processInfo.systemUptime < waiterDeadline {
            let waiterCount = await engine.syncCompletionWaiters.count
            if waiterCount > 0 {
                waiterRegistered = true
                break
            }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTAssertTrue(waiterRegistered, "syncNow(waitIfInFlight: true) must register as a waiter before releasing first pull")

        await transport.releaseFirstPull()
        let firstSnap = await firstSyncTask.value
        let waiterSnap = await waitingTask.value

        if case .error = firstSnap.syncState {
            // Expected error state after transport failure.
        } else {
            XCTFail("Expected .error sync state after failed pull, got \(firstSnap.syncState)")
        }
        if case .error = waiterSnap.syncState {
            // Expected waiter snapshot to observe completed error state without hanging.
        } else {
            XCTFail("Expected waiter to observe .error sync state, got \(waiterSnap.syncState)")
        }
        let leftoverWaiters = await engine.syncCompletionWaiters.count
        XCTAssertEqual(leftoverWaiters, 0)
    }

    func testSyncSnapshotReloadTransitionPolicy() {
        let t1 = Date(timeIntervalSince1970: 1_700_000_000)
        let t2 = Date(timeIntervalSince1970: 1_700_000_060)

        let initial = SyncSnapshot(pendingUploadsCount: 0, lastSyncDate: nil)
        let firstSync = SyncSnapshot(pendingUploadsCount: 0, lastSyncDate: t1)
        let secondSync = SyncSnapshot(pendingUploadsCount: 0, lastSyncDate: t2)
        let resetStore = SyncSnapshot(pendingUploadsCount: 0, lastSyncDate: nil)
        let queuedUpload = SyncSnapshot(pendingUploadsCount: 2, lastSyncDate: t1)
        let drainedOne = SyncSnapshot(pendingUploadsCount: 1, lastSyncDate: t1)

        XCTAssertTrue(SyncSnapshot.shouldReloadWorkspace(from: initial, to: firstSync))
        XCTAssertTrue(SyncSnapshot.shouldReloadWorkspace(from: firstSync, to: secondSync))
        XCTAssertFalse(SyncSnapshot.shouldReloadWorkspace(from: firstSync, to: firstSync))
        XCTAssertFalse(SyncSnapshot.shouldReloadWorkspace(from: firstSync, to: resetStore))
        XCTAssertFalse(SyncSnapshot.shouldReloadWorkspace(from: firstSync, to: queuedUpload))
        XCTAssertTrue(SyncSnapshot.shouldReloadWorkspace(from: queuedUpload, to: drainedOne))
    }

    func testAudit1131TonaAppReconnectReloadAndDeferredRevocationInvariants() throws {
        let root = iosRootURL()

        let syncCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/SyncCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(syncCoord.contains("public func setOnSyncCompleted(_ handler: (@MainActor () async -> Void)?)"))
        XCTAssertTrue(syncCoord.contains("SyncSnapshot.shouldReloadWorkspace(from: prev, to: snap)"))
        XCTAssertTrue(syncCoord.contains("await syncEngine.syncNow(waitIfInFlight: true)"))

        let chatVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )
        let reloadStart = try XCTUnwrap(chatVM.range(of: "public func reloadCachedChatList() async"))
        let reloadEnd = try XCTUnwrap(
            chatVM.range(of: "private func applyModels(", range: reloadStart.upperBound..<chatVM.endIndex)
        )
        let reloadSlice = String(chatVM[reloadStart.lowerBound..<reloadEnd.lowerBound])
        XCTAssertTrue(reloadSlice.contains("await offlineStore.cachedChats()"))
        XCTAssertTrue(reloadSlice.contains("applyChatList(cachedChats)"))
        XCTAssertFalse(reloadSlice.contains("cancelActiveStream"))
        XCTAssertFalse(reloadSlice.contains("reconcileActiveChat"))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("private weak var pendingDeferredRevocationClient: TonaHTTPClient?"))
        XCTAssertTrue(appState.contains("sync.setOnSyncCompleted"))
        XCTAssertTrue(appState.contains("await self?.handleBackgroundSyncCompleted()"))
        XCTAssertTrue(appState.contains("guard !showOnboarding, !lockManager.isLocked, !isPairing else { return }"))
        XCTAssertTrue(appState.contains("await workspaceVM.loadAll(isOnline: false, isDemoMode: isDemoMode || isUITesting)"))
        XCTAssertTrue(appState.contains("await chatVM.reloadCachedChatList("))
        XCTAssertTrue(appState.contains("if auth.isPairing {"))
        XCTAssertTrue(appState.contains("pendingDeferredRevocationClient = revokedClient"))
        XCTAssertTrue(appState.contains("await flushDeferredRevocationIfNeeded()"))

        let authCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(authCoord.contains("private var pairingAttemptID: UInt64 = 0"))
        XCTAssertTrue(authCoord.contains("pairingAttemptID &+= 1"))
        XCTAssertTrue(authCoord.contains("let attemptID = pairingAttemptID"))
        XCTAssertGreaterThanOrEqual(
            authCoord.components(separatedBy: "if pairingAttemptID == attemptID").count - 1,
            2
        )
    }
}

private actor Audit1131Counter {
    private var count: Int = 0
    func increment() { count += 1 }
    func value() -> Int { count }
}

private actor Audit1131DelayedPullTransport: SyncTransportProtocol {
    private let failFirstPull: Bool
    private var pullCount = 0
    private var firstPullStarted = false
    private var firstPullReleased = false
    private var startWaiters: [CheckedContinuation<Void, Never>] = []
    private var gate: CheckedContinuation<Void, Never>?
    private(set) var uploadedFilenames: [String] = []

    init(failFirstPull: Bool = false) {
        self.failFirstPull = failFirstPull
    }

    func waitUntilFirstPullStarted() async {
        if firstPullStarted { return }
        await withCheckedContinuation { continuation in
            startWaiters.append(continuation)
        }
    }

    func releaseFirstPull() {
        firstPullReleased = true
        gate?.resume()
        gate = nil
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        SyncPushResponse(cursor: 1, results: [])
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        pullCount += 1
        if pullCount == 1 {
            firstPullStarted = true
            let waiters = startWaiters
            startWaiters = []
            for waiter in waiters {
                waiter.resume()
            }
            if !firstPullReleased {
                await withCheckedContinuation { continuation in
                    gate = continuation
                }
            }
            if failFirstPull {
                throw URLError(.networkConnectionLost)
            }
        }
        return SyncPullResponse(cursor: Int64(pullCount), epoch: epoch ?? "ep-1131")
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        uploadedFilenames.append(filename)
        return TonaDocument(
            id: "doc-uploaded-\(uploadedFilenames.count)",
            origName: filename,
            title: filename,
            folder: "Inbox",
            docDate: "2026-12-14",
            amount: ""
        )
    }
}

private final class Audit1131HandlerBox: @unchecked Sendable {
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

private final class Audit1131MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1131HandlerBox()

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
