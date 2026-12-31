// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class AuditA33HardeningTests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    private func makeStore() -> OfflineWorkspaceStore {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-a33-tests-\(UUID().uuidString)", isDirectory: true)
        tempDirs.append(dir)
        return OfflineWorkspaceStore(directoryURL: dir)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    private func source(_ relativePath: String) throws -> String {
        try String(contentsOf: iosRootURL().appendingPathComponent(relativePath), encoding: .utf8)
    }

    // MARK: - Lost push response must not replace a possibly applied op

    func testLostPushResponseKeepsOpIDAndAppendsNextEdit() async throws {
        let store = makeStore()
        let server = MockSyncTransport()
        let transport = A33AppliedThenThrowTransport(server: server)
        let engine = SyncEngine(store: store, transport: transport)

        _ = try await store.saveNoteOffline(path: "a.md", name: "a", text: "v1", baseRev: "")
        let queuedOps = await store.outbox()
        let firstOpID = try XCTUnwrap(queuedOps.first?.opID)
        _ = await engine.syncNow()
        let appliedFirst = await server.appliedOpIDs
        XCTAssertTrue(appliedFirst.contains(firstOpID), "server applied the op before the response was lost")
        let afterLoss = await store.outbox()
        XCTAssertEqual(afterLoss.map(\.opID), [firstOpID], "op stays queued after a transport error")

        _ = try await store.saveNoteOffline(path: "a.md", name: "a", text: "v2", baseRev: "")
        let queued = await store.outbox()
        XCTAssertEqual(queued.count, 2)
        XCTAssertEqual(queued.first?.opID, firstOpID, "attempted op keeps its op_id")
        XCTAssertEqual(queued.last?.payload.text, "v2")

        _ = await engine.syncNow()
        let remaining = await store.outbox()
        XCTAssertTrue(remaining.isEmpty)
        let notices = await store.conflictNotices()
        XCTAssertTrue(notices.isEmpty, "no false conflict copy")
        let serverNotes = await server.currentServerNotes()
        XCTAssertEqual(serverNotes["a.md"]?.text, "v2")
    }

    func testNeverSentNoteSaveStillCoalesces() async throws {
        let store = makeStore()
        _ = try await store.saveNoteOffline(path: "b.md", name: "b", text: "v1", baseRev: "")
        _ = try await store.saveNoteOffline(path: "b.md", name: "b", text: "v2", baseRev: "")
        let outbox = await store.outbox()
        XCTAssertEqual(outbox.count, 1)
        XCTAssertEqual(outbox.first?.payload.text, "v2")
    }

    func testAttemptedOpIDsPersistAndLegacyStateDecodes() async throws {
        let store = makeStore()
        _ = try await store.saveNoteOffline(path: "c.md", name: "c", text: "v1", baseRev: "")
        let queuedOps = await store.outbox()
        let opID = try XCTUnwrap(queuedOps.first?.opID)
        try await store.markPushAttempted([opID])
        let reloaded = OfflineWorkspaceStore(directoryURL: await store.directoryURL)
        let attempted = await reloaded.attemptedOpIDs()
        XCTAssertEqual(attempted, [opID])

        let legacy = Data("{\"clientID\":\"x\"}".utf8)
        let state = try JSONDecoder().decode(OfflineWorkspaceState.self, from: legacy)
        XCTAssertEqual(state.attemptedOpIDs, [])
    }

    func testAttemptedOpIDsArePrunedWhenOpLeavesOutbox() async throws {
        let store = makeStore()
        _ = try await store.saveNoteOffline(path: "d.md", name: "d", text: "v1", baseRev: "")
        let queuedOps = await store.outbox()
        let opID = try XCTUnwrap(queuedOps.first?.opID)
        try await store.markPushAttempted([opID])
        let response = SyncPushResponse(results: [SyncPushResultItem(opID: opID, status: "applied", entityID: "d.md", noteRev: 1)])
        _ = try await store.recordPushResults(response)
        let attempted = await store.attemptedOpIDs()
        XCTAssertTrue(attempted.isEmpty)
    }

    // MARK: - Oversized notes are refused before queueing

    func testOversizedNoteIsRefusedBeforeQueueing() async throws {
        let store = makeStore()
        let atLimit = String(repeating: "a", count: NoteLimits.maxNoteBytes)
        _ = try await store.saveNoteOffline(path: "e.md", name: "e", text: atLimit, baseRev: "")
        let tooBig = atLimit + "a"
        do {
            _ = try await store.saveNoteOffline(path: "f.md", name: "f", text: tooBig, baseRev: "")
            XCTFail("expected noteTooLarge")
        } catch let error as OfflineWorkspaceError {
            XCTAssertEqual(error, .noteTooLarge(limitKiB: 256))
            XCTAssertFalse((error.errorDescription ?? "").isEmpty)
        }
        let paths = await store.outbox().map(\.entityID)
        XCTAssertEqual(paths, ["e.md"])
        XCTAssertEqual(NoteLimits.maxNoteBytes, 256 * 1024)
        XCTAssertTrue(NoteLimits.exceedsMaxBytes(String(repeating: "\u{00e9}", count: 131_073)))
    }

    // MARK: - Rejected note.save keeps the user's text

    func testRejectedNoteSaveKeepsDraftText() async throws {
        let store = makeStore()
        _ = try await store.saveNoteOffline(path: "g.md", name: "g", text: "precious offline edit", baseRev: "")
        let queuedOps = await store.outbox()
        let opID = try XCTUnwrap(queuedOps.first?.opID)
        let response = SyncPushResponse(results: [
            SyncPushResultItem(opID: opID, status: "rejected", entityID: "g.md", message: "note too large"),
        ])
        _ = try await store.recordPushResults(response)
        let rejected = await store.rejectedOps()
        XCTAssertEqual(rejected.first?.draftText, "precious offline edit")
        try await store.removeRejectedOp(opID: opID)
        let afterDiscard = await store.rejectedOps()
        XCTAssertTrue(afterDiscard.isEmpty)
    }

    func testQuarantinedNoteSaveKeepsDraftText() async throws {
        let store = makeStore()
        _ = try await store.saveNoteOffline(path: "h.md", name: "h", text: "oversized body", baseRev: "")
        let queuedOps = await store.outbox()
        let opID = try XCTUnwrap(queuedOps.first?.opID)
        try await store.quarantineOutboxOp(opID: opID, reason: "HTTP 413")
        let rejected = await store.rejectedOps()
        XCTAssertEqual(rejected.first?.draftText, "oversized body")
    }

    func testRejectedOpDecodesWithoutDraftField() throws {
        let json = """
        {"opID":"o1","kind":"note.save","entityID":"x.md","reason":"r","rejectedAt":0}
        """
        let op = try JSONDecoder().decode(RejectedSyncOp.self, from: Data(json.utf8))
        XCTAssertNil(op.draftText)
    }

    // MARK: - retry and unknown statuses keep the op

    func testRetryAndUnknownStatusesKeepOpWithSameID() async throws {
        for status in ["retry", "future_status"] {
            let store = makeStore()
            _ = try await store.saveNoteOffline(path: "i.md", name: "i", text: "v1", baseRev: "")
            let queuedOps = await store.outbox()
            let opID = try XCTUnwrap(queuedOps.first?.opID)
            let response = SyncPushResponse(results: [SyncPushResultItem(opID: opID, status: status, entityID: "i.md")])
            XCTAssertTrue(response.results[0].isRetry)
            _ = try await store.recordPushResults(response)
            let outbox = await store.outbox()
            XCTAssertEqual(outbox.map(\.opID), [opID], "status \(status) keeps the op")
            let rejected = await store.rejectedOps()
            XCTAssertTrue(rejected.isEmpty)
            let note = await store.cachedNote(path: "i.md")
            XCTAssertEqual(note?.text, "v1")
        }
        XCTAssertFalse(SyncPushResultItem(opID: "x", status: "applied").isRetry)
        XCTAssertFalse(SyncPushResultItem(opID: "x", status: "rejected").isRetry)
        XCTAssertFalse(SyncPushResultItem(opID: "x", status: "duplicate").isRetry)
        XCTAssertFalse(SyncPushResultItem(opID: "x", status: "conflict_copy").isRetry)
    }

    func testRetryBacksOffInsteadOfHammeringTheHost() async throws {
        let store = makeStore()
        let transport = A33StatusTransport(status: "retry")
        let engine = SyncEngine(store: store, transport: transport)
        _ = try await store.saveNoteOffline(path: "j.md", name: "j", text: "v1", baseRev: "")
        _ = await engine.syncNow()
        let afterFirst = await transport.pushCalls
        XCTAssertEqual(afterFirst, 1)
        _ = await engine.syncNow()
        let afterSecond = await transport.pushCalls
        XCTAssertEqual(afterSecond, 1, "second pass inside the backoff window does not push")
        let outbox = await store.outbox()
        XCTAssertEqual(outbox.count, 1)
    }

    func testRetryDelayIsExponentialAndCapped() {
        XCTAssertEqual(SyncEngine.retryDelay(attempt: 1), 2)
        XCTAssertEqual(SyncEngine.retryDelay(attempt: 2), 4)
        XCTAssertEqual(SyncEngine.retryDelay(attempt: 3), 8)
        XCTAssertEqual(SyncEngine.retryDelay(attempt: 40), 60)
    }

    // MARK: - Pairing that discards pending work needs confirmation

    func testPendingLossConfirmationPolicy() throws {
        let a = try XCTUnwrap(URL(string: "https://a.example.com"))
        let b = try XCTUnwrap(URL(string: "https://b.example.com"))
        func needs(demo: Bool = false, prev: URL?, next: URL, pending: Int) -> Bool {
            PairingPolicy.requiresPendingLossConfirmation(
                wasDemoMode: demo, previousBaseURL: prev, newBaseURL: next, pendingCount: pending
            )
        }
        XCTAssertTrue(needs(prev: a, next: b, pending: 3))
        XCTAssertTrue(needs(prev: nil, next: b, pending: 1))
        XCTAssertFalse(needs(prev: a, next: b, pending: 0), "nothing pending")
        XCTAssertFalse(needs(prev: a, next: a, pending: 5), "same host keeps the store")
        XCTAssertFalse(needs(demo: true, prev: nil, next: b, pending: 5), "demo data is seed only")
    }

    func testEveryPairingEntryPointUsesTheConfirmationGate() throws {
        for file in ["Sources/TonaApp/Views/Onboarding/OnboardingView.swift", "Sources/TonaApp/Views/Settings/SettingsView.swift"] {
            XCTAssertFalse(try source(file).contains("appState.pair(rawURL"), "\(file) must use requestPair")
        }
        let state = try source("Sources/TonaApp/State/AppState.swift")
        XCTAssertFalse(state.contains("await pair(rawURL: request.rawURL)"))
        XCTAssertFalse(state.contains("await pair(rawURL: confirmed.rawURL)"))
        XCTAssertTrue(state.contains("await requestPair(rawURL: request.rawURL)"))
    }

    // MARK: - Superseded device token is revoked best effort

    func testBoundedRevokeRunsOnceAndTimesOut() async {
        let counter = A33Counter()
        await PairingPolicy.runBoundedRevoke(timeoutNanoseconds: 1_000_000_000) { await counter.bump() }
        let calls = await counter.value
        XCTAssertEqual(calls, 1)

        let started = ProcessInfo.processInfo.systemUptime
        await PairingPolicy.runBoundedRevoke(timeoutNanoseconds: 50_000_000) {
            try await Task.sleep(nanoseconds: 20_000_000_000)
        }
        XCTAssertLessThan(ProcessInfo.processInfo.systemUptime - started, 5.0)
        await PairingPolicy.revokeSupersededSession(outgoingClient: nil)
    }

    func testEverySessionOverwritingPathRevokesFirst() throws {
        let text = try source("Sources/TonaApp/State/AuthCoordinator.swift")
        // Functions that clear or replace the stored session, with the reason each one is allowed to skip
        // the revoke (the host already revoked it, or the function revokes on its own).
        let exempt: Set<String> = ["verifySessionIfNeeded", "clearRevokedSession", "signOut"]
        let markers = ["sessionStore.save(", "sessionStore.clear", "clearSessionAndWorkspace"]
        let parts = text.components(separatedBy: "\n    public func ")
        XCTAssertGreaterThan(parts.count, 5)
        var checked = 0
        for part in parts.dropFirst() {
            let name = String(part.prefix { $0 != "(" })
            guard markers.contains(where: { part.contains($0) }) else { continue }
            checked += 1
            if exempt.contains(name) { continue }
            XCTAssertTrue(
                part.contains("revokeSupersededSession"),
                "\(name) overwrites or clears the stored session without revokeSupersededSession"
            )
        }
        XCTAssertGreaterThanOrEqual(checked, 4)
    }
}

private actor A33Counter {
    private(set) var value = 0
    func bump() { value += 1 }
}

/// Applies every pushed op on the server, then loses the response once.
private actor A33AppliedThenThrowTransport: SyncTransportProtocol {
    private let server: MockSyncTransport
    private var dropNext = true

    init(server: MockSyncTransport) { self.server = server }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        let response = try await server.pushSyncOps(request)
        if dropNext {
            dropNext = false
            throw URLError(.networkConnectionLost)
        }
        return response
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        try await server.pullSyncDelta(since: cursor, epoch: epoch)
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        try await server.uploadPendingDocument(filename: filename, data: data)
    }
}

private actor A33StatusTransport: SyncTransportProtocol {
    private let status: String
    private(set) var pushCalls = 0

    init(status: String) { self.status = status }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        pushCalls += 1
        return SyncPushResponse(results: request.ops.map {
            SyncPushResultItem(opID: $0.opID, status: status, entityID: $0.entityID)
        })
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        SyncPullResponse(cursor: 0)
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        throw URLError(.badServerResponse)
    }
}
