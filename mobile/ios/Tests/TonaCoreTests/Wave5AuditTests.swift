// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class Wave5AuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-wave5-audit-\(UUID().uuidString)", isDirectory: true)
    }

    func testMergeRemoteNotesPreservesPendingLocalNoteAgainstDeleteAndBodyOverwrite() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        _ = try await store.saveNoteOffline(
            path: "ops/plan.md",
            name: "Plan",
            text: "Unsynced offline draft",
            baseRev: "1",
            syncRev: 1
        )

        // Incremental pull with a remote tombstone (empty text + deletedAt) must not hide the pending note.
        let deleteDelta = SyncPullResponse(
            cursor: 10,
            epoch: "ep-1",
            notes: [
                CachedNote(
                    path: "ops/plan.md",
                    name: "Plan",
                    text: "",
                    rev: "2",
                    syncRev: 2,
                    deletedAt: Date()
                ),
            ]
        )
        try await store.applyPullDelta(deleteDelta)

        let afterTombstone = await store.cachedNote(path: "ops/plan.md")
        XCTAssertNotNil(afterTombstone, "Pending offline note must not be hidden by remote delete tombstone")
        XCTAssertEqual(afterTombstone?.text, "Unsynced offline draft")
        XCTAssertNil(afterTombstone?.deletedAt)

        // Incremental pull with a non-empty remote body must not overwrite the pending offline draft.
        let overwriteDelta = SyncPullResponse(
            cursor: 11,
            epoch: "ep-1",
            notes: [
                CachedNote(
                    path: "ops/plan.md",
                    name: "Plan Renamed",
                    text: "Remote server body",
                    rev: "3",
                    syncRev: 3
                ),
            ]
        )
        try await store.applyPullDelta(overwriteDelta)

        let afterOverwrite = await store.cachedNote(path: "ops/plan.md")
        XCTAssertEqual(afterOverwrite?.text, "Unsynced offline draft")
        XCTAssertEqual(afterOverwrite?.name, "Plan Renamed")
        XCTAssertEqual(afterOverwrite?.syncRev, 1)
    }

    func testApplyResetSnapshotPreservesPendingOfflineNotesAndTodos() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let (pendingTodo, _) = try await store.createTodoOffline(
            title: "Offline pending task",
            dueBucket: "today",
            listName: "Work"
        )
        _ = try await store.saveNoteOffline(
            path: "notes/offline.md",
            name: "Offline Note",
            text: "Local pending text",
            baseRev: "0",
            syncRev: 0
        )

        // Seed a non-pending synced item that should be replaced by the reset snapshot.
        try await store.cacheRemoteSnapshot(
            todos: [TodoItem(id: "t-stale", title: "Stale synced todo", dueBucket: "today")],
            notes: [CachedNote(path: "notes/stale.md", name: "Stale", text: "Old", rev: "1", syncRev: 1)]
        )

        let resetDelta = SyncPullResponse(
            cursor: 50,
            epoch: "ep-restored",
            reset: true,
            todos: [
                TodoItem(id: "t-restored", title: "Restored server todo", dueBucket: "today", sortKey: "V"),
            ],
            notes: [
                CachedNote(path: "notes/restored.md", name: "Restored", text: "From backup", rev: "5", syncRev: 5),
                CachedNote(path: "notes/offline.md", name: "Offline Note", text: "Older backup text", rev: "1", syncRev: 1),
            ]
        )
        try await store.applyPullDelta(resetDelta)

        let activeTodos = await store.activeTodos()
        let todoIDs = Set(activeTodos.map(\.id))
        XCTAssertTrue(todoIDs.contains(pendingTodo.id), "Pending offline todo must survive reset snapshot")
        XCTAssertTrue(todoIDs.contains("t-restored"), "Restored server todo must be included")
        XCTAssertFalse(todoIDs.contains("t-stale"), "Non-pending stale todo must be dropped on reset")

        let pendingNote = await store.cachedNote(path: "notes/offline.md")
        XCTAssertEqual(pendingNote?.text, "Local pending text")
        let restoredNote = await store.cachedNote(path: "notes/restored.md")
        XCTAssertEqual(restoredNote?.text, "From backup")
        let staleNote = await store.cachedNote(path: "notes/stale.md")
        XCTAssertNil(staleNote, "Non-pending stale note must be dropped on reset")
    }

    func testNoteVersionTimelineOrdersOldestToNewestWithCurrentAtRightmostIndex() throws {
        let now = Date()
        let t1 = now.addingTimeInterval(-3600)
        let t2 = now.addingTimeInterval(-1800)
        let t3 = now.addingTimeInterval(-600)

        // Go GET /api/notes/versions returns newest-first.
        let newestFirst = [
            NoteVersion(id: "300", time: t3, size: 30),
            NoteVersion(id: "200", time: t2, size: 20),
            NoteVersion(id: "100", time: t1, size: 10),
        ]
        let timeline = NoteVersion.chronologicalTimeline(from: newestFirst, currentLabel: "Current")
        XCTAssertEqual(timeline.map(\.id), ["100", "200", "300", NoteVersion.currentSentinelID])
        XCTAssertEqual(timeline.last?.displayLabel, "Current")

        // Already-chronological demo versions remain oldest..newest with Current appended.
        let oldestFirst = [
            NoteVersion(id: "v1", time: t1, size: 10, label: "v1"),
            NoteVersion(id: "v2", time: t2, size: 20, label: "v2"),
        ]
        let demoTimeline = NoteVersion.chronologicalTimeline(from: oldestFirst, currentLabel: "Current")
        XCTAssertEqual(demoTimeline.map(\.id), ["v1", "v2", NoteVersion.currentSentinelID])

        // Empty history stays empty.
        XCTAssertTrue(NoteVersion.chronologicalTimeline(from: []).isEmpty)

        // Verify NoteDetailView wires chronologicalTimeline, .task(id: notePath), and restores Current on close/edit.
        let iosRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let detailSource = try String(
            contentsOf: iosRoot.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(detailSource.contains(".task(id: notePath)"))
        XCTAssertTrue(detailSource.contains("NoteVersion.chronologicalTimeline("))
        XCTAssertTrue(detailSource.contains("closeHistoryAndRestoreCurrent()"))
    }

    func testChatSelectionPolicyPreservesActiveChatAcrossRefresh() throws {
        let c1 = ChatMeta(id: "c1", title: "First")
        let c2 = ChatMeta(id: "c2", title: "Second")

        XCTAssertEqual(
            ChatSelectionPolicy.resolveActiveChatID(currentActiveID: "c2", refreshedChats: [c1, c2], isStreaming: false),
            "c2"
        )
        XCTAssertEqual(
            ChatSelectionPolicy.resolveActiveChatID(currentActiveID: "c2", refreshedChats: [c1], isStreaming: false),
            "c1"
        )
        XCTAssertEqual(
            ChatSelectionPolicy.resolveActiveChatID(currentActiveID: "c-new", refreshedChats: [c1], isStreaming: true),
            "c-new"
        )
        XCTAssertEqual(
            ChatSelectionPolicy.resolveActiveChatID(currentActiveID: nil, refreshedChats: [c1, c2], isStreaming: false),
            "c1"
        )
        XCTAssertNil(
            ChatSelectionPolicy.resolveActiveChatID(currentActiveID: nil, refreshedChats: [], isStreaming: false)
        )

        let iosRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let vmSource = try String(
            contentsOf: iosRoot.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(vmSource.contains("ChatSelectionPolicy.resolveActiveChatID("))
    }

    func testChartSpecTreatsHorizontalBarAsBarChart() throws {
        XCTAssertTrue(ChartSpec(kind: "bar").isBar)
        XCTAssertTrue(ChartSpec(kind: "horizontal_bar").isBar)
        XCTAssertFalse(ChartSpec(kind: "line").isBar)
        XCTAssertFalse(ChartSpec(kind: "LINE").isBar)

        let iosRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let canvasSource = try String(
            contentsOf: iosRoot.appendingPathComponent("Sources/TonaApp/Views/Chat/CanvasSheetView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(canvasSource.contains("chart?.spec.isBar"))
        XCTAssertFalse(canvasSource.contains("chart?.spec.kind == \"bar\""))
    }
}
