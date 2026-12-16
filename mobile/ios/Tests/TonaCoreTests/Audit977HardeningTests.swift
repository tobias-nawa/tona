// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class Audit977HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit977-\(UUID().uuidString)", isDirectory: true)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testInFlightNoteSaveIsNotCoalescedAndQueuedSaveRebasesOnServerRev() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.seedIfEmpty(
            todos: [],
            notes: [
                CachedNote(
                    path: "notes/plan.md",
                    name: "Plan",
                    text: "v1",
                    rev: "r5",
                    syncRev: 5,
                    contentRev: "r5",
                    bodyLoaded: true
                ),
            ],
            documents: [],
            chats: []
        )
        try await store.applyPullDelta(SyncPullResponse(cursor: 5, epoch: "ep-977"))

        let (_, op1) = try await store.saveNoteOffline(
            path: "notes/plan.md",
            name: "Plan",
            text: "v2",
            baseRev: "r5",
            syncRev: 5
        )
        let transport = Audit977BlockingSyncTransport()
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        let syncTask = Task { await engine.syncNow() }
        await transport.waitUntilFirstPushStarted()

        // While op1 is in-flight, edit again twice: op1 must stay untouched while op2/op3 coalesce after it.
        let (_, op2) = try await store.saveNoteOffline(
            path: "notes/plan.md",
            name: "Plan",
            text: "v3",
            baseRev: "r5",
            syncRev: 5
        )
        let (_, op3) = try await store.saveNoteOffline(
            path: "notes/plan.md",
            name: "Plan",
            text: "v4",
            baseRev: "r5",
            syncRev: 5
        )
        let midOutbox = await store.outbox()
        XCTAssertEqual(midOutbox.count, 2, "In-flight op1 must stay separate from queued follow-up save")
        XCTAssertEqual(midOutbox[0].opID, op1.opID)
        XCTAssertEqual(midOutbox[0].payload.text, "v2")
        XCTAssertNotEqual(midOutbox[1].opID, op1.opID)
        XCTAssertEqual(midOutbox[1].opID, op3.opID)
        XCTAssertNotEqual(op2.opID, op1.opID)
        XCTAssertEqual(midOutbox[1].payload.text, "v4")

        await transport.releaseFirstPush()
        _ = await syncTask.value

        let pushedBatches = await transport.recordedBatches()
        XCTAssertEqual(pushedBatches.count, 2)
        XCTAssertEqual(pushedBatches[0].map(\.opID), [op1.opID])
        XCTAssertEqual(pushedBatches[0][0].baseRev, 5)
        XCTAssertEqual(pushedBatches[1].map(\.opID), [op3.opID])
        XCTAssertEqual(pushedBatches[1][0].baseRev, 6, "Queued follow-up save must rebase to server note_rev 6")
        XCTAssertNil(pushedBatches[1][0].payload.contentRev, "Stale content_rev must be cleared after rebase")
        XCTAssertEqual(pushedBatches[1][0].payload.text, "v4")

        let finalOutbox = await store.outbox()
        XCTAssertTrue(finalOutbox.isEmpty)
        let finalNote = await store.cachedNote(path: "notes/plan.md")
        XCTAssertEqual(finalNote?.text, "v4")
        XCTAssertEqual(finalNote?.syncRev, 7)
    }

    func testFormulaEvaluatorNeverOverflowsLargeFiniteResultsToInf() {
        let largePositive = "1" + String(repeating: "0", count: 305)
        let largeNegative = "-" + largePositive
        let posResult = FormulaEvaluator.evaluate(largePositive)
        let negResult = FormulaEvaluator.evaluate(largeNegative)

        XCTAssertNotNil(posResult)
        XCTAssertNotNil(negResult)
        XCTAssertFalse((posResult ?? "").lowercased().contains("inf"), "Unexpected inf result: \(posResult ?? "nil")")
        XCTAssertFalse((negResult ?? "").lowercased().contains("inf"), "Unexpected -inf result: \(negResult ?? "nil")")
        XCTAssertEqual(posResult, "1e+305")
        XCTAssertEqual(negResult, "-1e+305")

        let overflow = "1" + String(repeating: "0", count: 310)
        XCTAssertNil(FormulaEvaluator.evaluate(overflow))
        XCTAssertEqual(FormulaEvaluator.evaluate("2450 * 1.19"), "2915.5")
        XCTAssertEqual(FormulaEvaluator.evaluate("-0"), "0")
    }

    func testAppStateSessionCheckAndTodoDetailDoneTitleWiring() throws {
        let root = iosRootURL()
        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        let activeStart = try XCTUnwrap(appState.range(of: "public func handleSceneActive() async"))
        let activeSlice = appState[activeStart.lowerBound...]
        XCTAssertTrue(activeSlice.contains("auth.sessionStore.load() == nil"))
        XCTAssertTrue(activeSlice.contains("await handleAuthRevoked()"))

        let unlockStart = try XCTUnwrap(appState.range(of: "public func unlockBiometrics() async"))
        let unlockSlice = appState[unlockStart.lowerBound...]
        XCTAssertTrue(unlockSlice.contains("auth.sessionStore.load() == nil"))
        XCTAssertTrue(unlockSlice.contains("await handleAuthRevoked()"))

        let authCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(authCoord.contains("public let sessionStore: SessionStoreProtocol"))

        let todoView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Todos/TodoDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(todoView.contains("TodoUpdateRequest(title: pendingTitle, done: !item.done)"))
    }
}

private actor Audit977BlockingSyncTransport: SyncTransportProtocol {
    private var batches: [[SyncOperation]] = []
    private var nextNoteRev: Int64 = 6
    private var firstPushStarted = false
    private var firstPushWaiters: [CheckedContinuation<Void, Never>] = []
    private var firstPushReleaseContinuation: CheckedContinuation<Void, Never>?
    private var firstPushReleased = false

    func waitUntilFirstPushStarted() async {
        if firstPushStarted { return }
        await withCheckedContinuation { cont in
            firstPushWaiters.append(cont)
        }
    }

    func releaseFirstPush() {
        firstPushReleased = true
        if let cont = firstPushReleaseContinuation {
            firstPushReleaseContinuation = nil
            cont.resume()
        }
    }

    func recordedBatches() -> [[SyncOperation]] {
        batches
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        batches.append(request.ops)
        let isFirst = batches.count == 1
        if isFirst {
            firstPushStarted = true
            let waiters = firstPushWaiters
            firstPushWaiters.removeAll()
            for waiter in waiters {
                waiter.resume()
            }
            if !firstPushReleased {
                await withCheckedContinuation { cont in
                    firstPushReleaseContinuation = cont
                }
            }
        }
        let results = request.ops.map { op -> SyncPushResultItem in
            let assigned = nextNoteRev
            nextNoteRev += 1
            return SyncPushResultItem(
                opID: op.opID,
                status: "applied",
                entityID: op.entityID,
                rev: String(assigned),
                noteRev: assigned
            )
        }
        return SyncPushResponse(cursor: nextNoteRev, results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        SyncPullResponse(cursor: max(cursor, nextNoteRev), epoch: epoch ?? "ep-977")
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        throw URLError(.unsupportedURL)
    }
}
