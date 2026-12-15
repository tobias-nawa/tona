// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class AuditA27HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audita27-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func readWorkspaceStateText(in dir: URL) throws -> String {
        try String(contentsOf: dir.appendingPathComponent("workspace-state.json"), encoding: .utf8)
    }

    // MARK: - Path A: Reset pull preserves pending todo deletion tombstone until drained

    func testResetPullPreservesPendingTodoDeleteTombstoneUntilDrained() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        var toDelete = TodoItem(
            id: "t-del",
            title: "PendingDeleteSecretTitle",
            subtasks: [TodoSubtask(text: "PendingDeleteSecretSubtask", done: false)],
            sortKey: "U",
            syncRev: 1
        )
        toDelete.excerpt = "PendingDeleteSecretExcerpt"
        let keep = TodoItem(id: "t-keep", title: "Keep Task", sortKey: "V", syncRev: 1)
        try await store.seedIfEmpty(todos: [toDelete, keep], notes: [], documents: [], chats: [])

        let maybeDeleteOp = try await store.deleteTodoOffline(
            id: "t-del",
            timestamp: "2026-12-15T12:00:00Z"
        )
        let deleteOp = try XCTUnwrap(maybeDeleteOp)

        let activeAfterDelete = await store.activeTodos()
        XCTAssertEqual(activeAfterDelete.map(\.id), ["t-keep"])

        // Server sends a reset snapshot before the offline .todoDelete op drains.
        let remoteActiveDeleted = TodoItem(
            id: "t-del",
            title: "PendingDeleteSecretTitle",
            sortKey: "U",
            syncRev: 2
        )
        let remoteKeep = TodoItem(id: "t-keep", title: "Keep Task Updated", sortKey: "V", syncRev: 2)
        let remoteNew = TodoItem(id: "t-new", title: "New Remote Task", sortKey: "W", syncRev: 2)

        for (cursor, epoch) in [(Int64(50), "epoch-2"), (Int64(51), "epoch-3")] {
            let resetDelta = SyncPullResponse(
                cursor: cursor,
                epoch: epoch,
                reset: true,
                todos: [remoteActiveDeleted, remoteKeep, remoteNew]
            )
            try await store.applyPullDelta(resetDelta)

            let active = await store.activeTodos()
            XCTAssertEqual(active.map(\.id), ["t-keep", "t-new"])
            let state = await store.currentState()
            let tombstone = state.todos.first(where: { $0.id == "t-del" })
            XCTAssertEqual(tombstone?.isDeleted, true)
            let pendingKinds = state.outbox.map(\.kind)
            XCTAssertEqual(pendingKinds, [.todoDelete])
        }

        // Once .todoDelete drains and the server settles, the tombstone is purged from disk.
        _ = try await store.recordPushResults(SyncPushResponse(results: [
            SyncPushResultItem(opID: deleteOp.opID, status: "applied", entityID: "t-del"),
        ]))
        let settledDelta = SyncPullResponse(
            cursor: 52,
            epoch: "epoch-3",
            todos: [TodoItem(id: "t-del", title: "", deletedAt: Date(), syncRev: 3)]
        )
        try await store.applyPullDelta(settledDelta)

        let finalState = await store.currentState()
        XCTAssertEqual(finalState.todos.map(\.id), ["t-keep", "t-new"])
        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in [
            "PendingDeleteSecretTitle",
            "PendingDeleteSecretSubtask",
            "PendingDeleteSecretExcerpt",
            "t-del",
        ] {
            XCTAssertFalse(rawJSON.contains(leaked), "workspace-state.json must purge \(leaked)")
        }
    }

    // MARK: - Path B: Repeated remote snapshots never resurrect pending delete and purge settled tombstones

    func testRepeatedRemoteSnapshotsNeverResurrectPendingDeleteAndPurgeSettledTombstones() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let toDelete = TodoItem(
            id: "t-del",
            title: "SnapshotDeleteSecretTitle",
            sortKey: "U",
            syncRev: 1
        )
        let keep = TodoItem(id: "t-keep", title: "Keep Task", sortKey: "V", syncRev: 1)
        let remoteSettled = TodoItem(
            id: "t-remote-del",
            title: "RemoteSettledSecretTitle",
            sortKey: "W",
            syncRev: 1
        )
        try await store.seedIfEmpty(
            todos: [toDelete, keep, remoteSettled],
            notes: [],
            documents: [],
            chats: []
        )

        let maybeDeleteOp = try await store.deleteTodoOffline(
            id: "t-del",
            timestamp: "2026-12-15T12:05:00Z"
        )
        let deleteOp = try XCTUnwrap(maybeDeleteOp)

        let remoteSnapshotTodos = [
            TodoItem(id: "t-del", title: "SnapshotDeleteSecretTitle", sortKey: "U", syncRev: 2),
            TodoItem(id: "t-keep", title: "Keep Task", sortKey: "V", syncRev: 2),
            TodoItem(id: "t-remote-del", title: "", deletedAt: Date(), syncRev: 2),
        ]

        // Repeated snapshots while .todoDelete is still pending must keep t-del hidden and purge t-remote-del.
        for _ in 0..<3 {
            try await store.cacheRemoteSnapshot(todos: remoteSnapshotTodos)
            let active = await store.activeTodos()
            XCTAssertEqual(active.map(\.id), ["t-keep"])
            let state = await store.currentState()
            XCTAssertEqual(state.todos.first(where: { $0.id == "t-del" })?.isDeleted, true)
            XCTAssertNil(state.todos.first(where: { $0.id == "t-remote-del" }))
        }

        let midJSON = try readWorkspaceStateText(in: dir)
        XCTAssertFalse(midJSON.contains("RemoteSettledSecretTitle"))
        XCTAssertFalse(midJSON.contains("t-remote-del"))

        // An empty snapshot followed by another full snapshot still keeps the pending tombstone intact.
        try await store.cacheRemoteSnapshot(todos: [])
        try await store.cacheRemoteSnapshot(todos: remoteSnapshotTodos)
        let activeAfterEmpty = await store.activeTodos()
        XCTAssertEqual(activeAfterEmpty.map(\.id), ["t-keep"])

        // Drain .todoDelete and verify the settled local tombstone is stripped on the next snapshot.
        _ = try await store.recordPushResults(SyncPushResponse(results: [
            SyncPushResultItem(opID: deleteOp.opID, status: "applied", entityID: "t-del"),
        ]))
        try await store.cacheRemoteSnapshot(todos: [
            TodoItem(id: "t-keep", title: "Keep Task", sortKey: "V", syncRev: 3),
        ])

        let finalState = await store.currentState()
        XCTAssertEqual(finalState.todos.map(\.id), ["t-keep"])
        let finalJSON = try readWorkspaceStateText(in: dir)
        XCTAssertFalse(finalJSON.contains("SnapshotDeleteSecretTitle"))
        XCTAssertFalse(finalJSON.contains("t-del"))
    }

    // MARK: - Defense in depth: pending .todoDelete outbox op blocks re-insertion even without local tombstone

    func testPendingTodoDeleteOutboxBlocksResurrectionWithoutLocalTombstone() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let op = SyncOperation(
            kind: .todoDelete,
            entityID: "t-orphan",
            clientTS: "2026-12-15T12:10:00Z",
            baseRev: 1,
            payload: SyncOpPayload(fieldClocks: ["deleted_at": "2026-12-15T12:10:00Z"], deletedAt: Date())
        )
        let degradedState = OfflineWorkspaceState(
            todos: [TodoItem(id: "t-keep", title: "Keep Task", sortKey: "V", syncRev: 1)],
            outbox: [op]
        )
        let stateData = try TonaJSONCoding.makeEncoder().encode(degradedState)
        try stateData.write(to: dir.appendingPathComponent("workspace-state.json"), options: [.atomic])

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let remoteOrphan = TodoItem(id: "t-orphan", title: "Should Not Resurrect", sortKey: "U", syncRev: 2)
        let remoteKeep = TodoItem(id: "t-keep", title: "Keep Task", sortKey: "V", syncRev: 2)

        try await store.applyPullDelta(SyncPullResponse(
            cursor: 60,
            todos: [remoteOrphan, remoteKeep]
        ))
        let activeAfterDelta = await store.activeTodos()
        XCTAssertEqual(activeAfterDelta.map(\.id), ["t-keep"])

        try await store.cacheRemoteSnapshot(todos: [remoteOrphan, remoteKeep])
        let activeAfterSnapshot = await store.activeTodos()
        XCTAssertEqual(activeAfterSnapshot.map(\.id), ["t-keep"])
        let stateAfterSnapshot = await store.currentState()
        XCTAssertNil(stateAfterSnapshot.todos.first(where: { $0.id == "t-orphan" }))
    }
}
