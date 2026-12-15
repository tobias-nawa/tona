// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class AuditA34HardeningTests: XCTestCase {
    private func makeStore() -> OfflineWorkspaceStore {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-a34-tests-\(UUID().uuidString)", isDirectory: true)
        return OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
    }

    private func source(_ relativePath: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        return try String(contentsOf: root.appendingPathComponent(relativePath), encoding: .utf8)
    }

    // MARK: - Edit based on an older body survives a pull that invalidated the cache

    func testSaveFromOlderBaseAfterPullQueuesOpWithOldBaseRev() async throws {
        let store = makeStore()
        try await store.cacheNotePage(NotePage(path: "ops/plan.md", name: "Plan", text: "Server v4", rev: "r4", syncRev: 4))
        try await store.applyPullDelta(SyncPullResponse(
            cursor: 10, epoch: "ep-34",
            notes: [CachedNote(path: "ops/plan.md", name: "Plan", text: "", rev: "r5", syncRev: 5, contentRev: "r5")]
        ))
        let invalidated = await store.cachedNote(path: "ops/plan.md")
        XCTAssertEqual(invalidated?.bodyLoaded, false)

        let (_, op) = try await store.saveNoteOffline(
            path: "ops/plan.md", name: "Plan", text: "typed while editor was open", baseRev: "r4", syncRev: 4
        )
        let outbox = await store.outbox()
        XCTAssertEqual(outbox.count, 1)
        XCTAssertEqual(op.baseRev, 4, "old base_rev makes the server answer conflict_copy")
        XCTAssertEqual(outbox.first?.payload.text, "typed while editor was open")
        XCTAssertEqual(outbox.first?.payload.contentRev, "r4")
    }

    func testSaveWithoutAnyLoadedBaseStillThrows() async throws {
        let store = makeStore()
        try await store.cacheRemoteSnapshot(notes: [
            CachedNote(path: "ops/stub.md", name: "Stub", text: "", rev: "r4", syncRev: 4, contentRev: "r4", bodyLoaded: false),
        ])
        do {
            _ = try await store.saveNoteOffline(path: "ops/stub.md", name: "Stub", text: "x", baseRev: "r4", syncRev: 4)
            XCTFail("a stub without a loaded body must not be overwritten")
        } catch let error as OfflineWorkspaceError {
            XCTAssertEqual(error, .noteBodyNotLoaded(path: "ops/stub.md"))
        }
    }

    func testSaveAfterPullRemovedTheNoteIsQueued() async throws {
        let store = makeStore()
        try await store.cacheNotePage(NotePage(path: "gone/a.md", name: "A", text: "v1", rev: "r1", syncRev: 1))
        try await store.applyPullDelta(SyncPullResponse(
            cursor: 11, epoch: "ep-34",
            notes: [CachedNote(path: "gone/a.md", name: "A", text: "", rev: "2", syncRev: 2, deletedAt: Date())]
        ))
        _ = try await store.saveNoteOffline(path: "gone/a.md", name: "A", text: "unsaved draft", baseRev: "r1", syncRev: 1)
        let outbox = await store.outbox()
        XCTAssertEqual(outbox.map(\.payload.text), ["unsaved draft"])
    }

    func testNoteDetailViewKeepsEditorWhenSaveIsRefused() throws {
        let detail = try source("Sources/TonaApp/Views/Notes/NoteDetailView.swift")
        XCTAssertTrue(detail.contains("guard let saved else {"))
        XCTAssertTrue(detail.contains("editBaselineText = previousBaseline"))
        XCTAssertTrue(detail.contains("isEditing = true"))
        let finish = try XCTUnwrap(detail.range(of: "private func finishEditingAndSave()"))
        let tail = String(detail[finish.upperBound...])
        let refuse = try XCTUnwrap(tail.range(of: "guard !workspaceVM.refusesOversizedNote(bodyText) else { return }"))
        let leave = try XCTUnwrap(tail.range(of: "isEditing = false"))
        XCTAssertLessThan(refuse.lowerBound, leave.lowerBound, "an oversized note stays in edit mode with its draft")
    }

    // MARK: - Unsaved text is never evicted by 403/404

    func testEvictNoteUnlessUnsavedKeepsQueuedAndRejectedNotes() async throws {
        let store = makeStore()
        try await store.cacheNotePage(NotePage(path: "q.md", name: "Q", text: "v1", rev: "r1", syncRev: 1))
        _ = try await store.saveNoteOffline(path: "q.md", name: "Q", text: "queued edit", baseRev: "r1", syncRev: 1)
        let evictedQueued = await store.evictNoteUnlessUnsaved(path: "q.md")
        XCTAssertFalse(evictedQueued)
        let queuedNote = await store.cachedNote(path: "q.md")
        XCTAssertNotNil(queuedNote)
        let queuedOps = await store.outbox()
        XCTAssertEqual(queuedOps.count, 1)

        try await store.quarantineOutboxOp(opID: try XCTUnwrap(queuedOps.first?.opID), reason: "rejected")
        let evictedDraft = await store.evictNoteUnlessUnsaved(path: "q.md")
        XCTAssertFalse(evictedDraft)
        let drafts = await store.rejectedOps()
        XCTAssertEqual(drafts.first?.draftText, "queued edit")

        try await store.cacheNotePage(NotePage(path: "clean.md", name: "C", text: "v1", rev: "r1", syncRev: 1))
        let evictedClean = await store.evictNoteUnlessUnsaved(path: "clean.md")
        XCTAssertTrue(evictedClean)
        let cleanNote = await store.cachedNote(path: "clean.md")
        XCTAssertNil(cleanNote)
    }

    // MARK: - To-do limits

    func testTodoLimitsMirrorServerCaps() {
        XCTAssertEqual(TodoLimits.maxTitle, 300)
        XCTAssertEqual(TodoLimits.maxListName, 60)
        XCTAssertEqual(TodoLimits.maxSubtasks, 50)
        XCTAssertEqual(TodoLimits.cleanedLength("a   b\n c"), 5, "whitespace runs collapse like the host")
        XCTAssertNoThrow(try TodoLimits.validate(title: String(repeating: "\u{00e9}", count: 300), listName: nil, subtasks: nil))
        XCTAssertThrowsError(try TodoLimits.validate(title: String(repeating: "a", count: 301), listName: nil, subtasks: nil))
        XCTAssertThrowsError(try TodoLimits.validate(title: nil, listName: String(repeating: "l", count: 61), subtasks: nil))
        let many = (0..<51).map { TodoSubtask(text: "s\($0)") }
        XCTAssertThrowsError(try TodoLimits.validate(title: nil, listName: nil, subtasks: many))
        let longStep = [TodoSubtask(text: String(repeating: "x", count: 301))]
        XCTAssertThrowsError(try TodoLimits.validate(title: nil, listName: nil, subtasks: longStep))
    }

    func testOverLongTodoIsRefusedBeforeQueueing() async throws {
        let store = makeStore()
        let tooLong = String(repeating: "t", count: 301)
        do {
            _ = try await store.createTodoOffline(title: tooLong)
            XCTFail("expected a limit error")
        } catch let error as OfflineWorkspaceError {
            XCTAssertEqual(error, .todoTitleTooLong(limit: 300))
            XCTAssertFalse((error.errorDescription ?? "").isEmpty)
        }
        let (item, _) = try await store.createTodoOffline(title: "ok")
        do {
            _ = try await store.updateTodoOffline(id: item.id, request: TodoUpdateRequest(title: tooLong))
            XCTFail("expected a limit error")
        } catch let error as OfflineWorkspaceError {
            XCTAssertEqual(error, .todoTitleTooLong(limit: 300))
        }
        let outbox = await store.outbox()
        XCTAssertEqual(outbox.count, 1, "only the valid create is queued")
        let todos = await store.activeTodos()
        XCTAssertEqual(todos.first?.title, "ok")
    }

    func testRejectedTodoOpKeepsItsTextAsDraft() async throws {
        let store = makeStore()
        let (_, op) = try await store.createTodoOffline(title: "Call the bank")
        try await store.quarantineOutboxOp(opID: op.opID, reason: "todo not found")
        let rejected = await store.rejectedOps()
        XCTAssertEqual(rejected.first?.draftText, "Call the bank")
    }

    // MARK: - SSE buffers are bounded

    func testSSELineAccumulatorRejectsNewlineFreeOverflow() throws {
        var accumulator = SSELineAccumulator(limit: 16)
        for byte in Array("0123456789abcdef".utf8) {
            XCTAssertNil(try accumulator.append(byte))
        }
        XCTAssertThrowsError(try accumulator.append(0x61)) { error in
            XCTAssertEqual((error as? TonaAPIError)?.code, "invalid_stream")
        }
    }

    func testSSELineAccumulatorSplitsLinesAndTrimsCR() throws {
        var accumulator = SSELineAccumulator(limit: 16)
        var lines: [String] = []
        for byte in Array("data: x\r\n\ntail".utf8) {
            if let line = try accumulator.append(byte) { lines.append(line) }
        }
        XCTAssertEqual(lines, ["data: x", ""])
        XCTAssertEqual(accumulator.takeRemainder(), "tail")
        XCTAssertNil(accumulator.takeRemainder())
    }

    func testSSEParserFlagsOversizedFrame() {
        var parser = SSEParser()
        let chunk = String(repeating: "a", count: 1024 * 1024)
        for _ in 0..<(SSEParser.maxFrameBytes / chunk.utf8.count + 1) {
            _ = parser.feedLine("data: " + chunk)
        }
        XCTAssertTrue(parser.overflowed)
        XCTAssertNil(parser.finish())
    }
}
