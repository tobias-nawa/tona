// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class Audit1035HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1035-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testRecordPushResultsHandlesDuplicateOpIDsWithoutTrapping() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let (_, op) = try await store.createTodoOffline(title: "Duplicate op test")

        let pushResp = SyncPushResponse(
            cursor: 3,
            results: [
                SyncPushResultItem(opID: op.opID, status: "applied", entityID: op.entityID),
                SyncPushResultItem(opID: op.opID, status: "duplicate", entityID: op.entityID),
            ]
        )
        let conflicts = try await store.recordPushResults(pushResp)
        XCTAssertTrue(conflicts.isEmpty)
        let remaining = await store.outbox()
        XCTAssertTrue(remaining.isEmpty)
    }

    func testPullResetIncrementalAndRemoteMergesHandleDuplicateEntityIDs() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let t1 = Date(timeIntervalSince1970: 1_700_000_000)
        let t2 = Date(timeIntervalSince1970: 1_700_000_100)

        let docOld = TonaDocument(
            id: "doc-1",
            origName: "old.pdf",
            title: "Old Title",
            folder: "Invoices",
            docDate: "2026-01-01",
            amount: "10.00"
        )
        let docNew = TonaDocument(
            id: "doc-1",
            origName: "new.pdf",
            title: "Latest Title",
            folder: "Invoices",
            docDate: "2026-01-02",
            amount: "20.00"
        )
        let chatOld = ChatMeta(id: "chat-1", title: "Old Chat", created: t1, updated: t1)
        let chatNew = ChatMeta(id: "chat-1", title: "Latest Chat", created: t1, updated: t2)
        let todoOld = TodoItem(id: "todo-1", title: "Old Todo", sortKey: "a")
        let todoNew = TodoItem(id: "todo-1", title: "Latest Todo", sortKey: "b")

        // Reset pull with duplicate IDs across todos, documents, and chats.
        try await store.applyPullDelta(
            SyncPullResponse(
                cursor: 5,
                epoch: "ep-1035",
                reset: true,
                todos: [todoOld, todoNew],
                notes: [],
                documents: [docOld, docNew],
                chats: [chatOld, chatNew]
            )
        )
        var state = await store.currentState()
        XCTAssertEqual(state.documents.map(\.id), ["doc-1"])
        XCTAssertEqual(state.documents.first?.title, "Latest Title")
        XCTAssertEqual(state.chats.map(\.id), ["chat-1"])
        XCTAssertEqual(state.chats.first?.title, "Latest Chat")
        XCTAssertEqual(state.todos.map(\.id), ["todo-1"])

        // Incremental delta with duplicate IDs in incoming arrays.
        let docUpdated = TonaDocument(
            id: "doc-1",
            origName: "new.pdf",
            title: "Delta Title",
            folder: "Taxes",
            docDate: "2026-01-03",
            amount: "30.00"
        )
        let chatUpdated = ChatMeta(id: "chat-1", title: "Delta Chat", created: t1, updated: t2.addingTimeInterval(60))
        let todoUpdated = TodoItem(id: "todo-1", title: "Delta Todo", sortKey: "c")
        try await store.applyPullDelta(
            SyncPullResponse(
                cursor: 6,
                epoch: "ep-1035",
                reset: false,
                todos: [todoNew, todoUpdated],
                notes: [],
                documents: [docNew, docUpdated],
                chats: [chatNew, chatUpdated]
            )
        )
        state = await store.currentState()
        XCTAssertEqual(state.documents.count, 1)
        XCTAssertEqual(state.documents.first?.title, "Delta Title")
        XCTAssertEqual(state.chats.count, 1)
        XCTAssertEqual(state.chats.first?.title, "Delta Chat")
        XCTAssertEqual(state.todos.count, 1)

        // Remote snapshot cache merges (mergeRemoteDocuments, mergeRemoteTodos, chats) with duplicates.
        try await store.cacheRemoteSnapshot(
            todos: [todoOld, todoUpdated],
            documents: [docOld, docUpdated],
            chats: [chatOld, chatUpdated]
        )
        state = await store.currentState()
        XCTAssertEqual(state.documents.count, 1)
        XCTAssertEqual(state.documents.first?.title, "Delta Title")
        XCTAssertEqual(state.chats.count, 1)
        XCTAssertEqual(state.chats.first?.title, "Delta Chat")
        XCTAssertEqual(state.todos.count, 1)
    }

    func testSeedIfEmptyDeduplicatesAndExcludesLocalScopeDocuments() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let doc1 = TonaDocument(
            id: "doc-shared",
            origName: "a.pdf",
            title: "First",
            folder: "Inbox",
            docDate: "2026-02-01",
            amount: "5.00",
            scope: "shared"
        )
        let doc1Latest = TonaDocument(
            id: "doc-shared",
            origName: "a.pdf",
            title: "Second",
            folder: "Inbox",
            docDate: "2026-02-01",
            amount: "5.00",
            scope: "shared"
        )
        let docLocal = TonaDocument(
            id: "doc-local",
            origName: "secret.pdf",
            title: "Secret",
            folder: "Private",
            docDate: "2026-02-02",
            amount: "999.00",
            scope: "local"
        )
        try await store.seedIfEmpty(
            todos: [
                TodoItem(id: "t1", title: "Old", sortKey: "a"),
                TodoItem(id: "t1", title: "New", sortKey: "b"),
            ],
            notes: [],
            documents: [doc1, doc1Latest, docLocal],
            chats: [
                ChatMeta(id: "c1", title: "Old"),
                ChatMeta(id: "c1", title: "New"),
            ]
        )
        let state = await store.currentState()
        XCTAssertEqual(state.todos.map(\.id), ["t1"])
        XCTAssertEqual(state.documents.map(\.id), ["doc-shared"])
        XCTAssertEqual(state.documents.first?.title, "Second")
        XCTAssertEqual(state.chats.map(\.id), ["c1"])
        XCTAssertEqual(state.chats.first?.title, "New")
    }

    func testNoteNodeFlattenedPagesSkipsLocalScopeAndEntireSubtree() {
        let localChild = NoteNode(path: "Private/Child", name: "Child")
        let localRoot = NoteNode(
            path: "Private",
            name: "Private",
            children: [localChild],
            scope: "local"
        )
        let sharedChild = NoteNode(path: "Work/Spec", name: "Spec")
        let sharedVirtual = NoteNode(path: "Work", name: "Work", virtual: true, children: [sharedChild])
        let pages = [localRoot, sharedVirtual].flatMap { $0.flattenedPages() }
        XCTAssertEqual(pages.map(\.path), ["Work/Spec"])
    }

    func testNoUniqueKeysWithValuesCallsExistUnderIOSSources() throws {
        let sourcesDir = iosRootURL().appendingPathComponent("Sources", isDirectory: true)
        guard let enumerator = FileManager.default.enumerator(
            at: sourcesDir,
            includingPropertiesForKeys: [.isRegularFileKey]
        ) else {
            XCTFail("Failed to enumerate \(sourcesDir.path)")
            return
        }
        var violations: [String] = []
        var scannedFiles = 0
        for case let fileURL as URL in enumerator where fileURL.pathExtension == "swift" {
            scannedFiles += 1
            let content = try String(contentsOf: fileURL, encoding: .utf8)
            if content.contains("Dictionary(uniqueKeysWithValues:") {
                violations.append(fileURL.path)
            }
        }
        XCTAssertGreaterThan(scannedFiles, 0, "Expected to scan Swift files under Sources/")
        XCTAssertTrue(
            violations.isEmpty,
            "Unsafe Dictionary(uniqueKeysWithValues:) found in iOS Sources: \(violations.joined(separator: ", "))"
        )
    }
}
