// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class SyncEngineTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-sync-tests-\(UUID().uuidString)", isDirectory: true)
    }

    func testFractionalIndexInitialAndAdjacentKeys() {
        for count in [1, 5, 25, 80] {
            let keys = FractionalIndex.initial(count: count)
            XCTAssertEqual(keys.count, count)
            for idx in keys.indices {
                XCTAssertTrue(FractionalIndex.isValid(keys[idx]), "Invalid key: \(keys[idx])")
                if idx > 0 {
                    XCTAssertLessThan(keys[idx - 1], keys[idx])
                }
            }
        }

        let midAB = FractionalIndex.between("a", "b")
        XCTAssertLessThan("a", midAB)
        XCTAssertLessThan(midAB, "b")
        XCTAssertTrue(FractionalIndex.isValid(midAB))

        let midAZB = FractionalIndex.between("az", "b")
        XCTAssertLessThan("az", midAZB)
        XCTAssertLessThan(midAZB, "b")
        XCTAssertTrue(FractionalIndex.isValid(midAZB))

        let beforeOne = FractionalIndex.between(nil, "1")
        XCTAssertLessThan(beforeOne, "1")
        XCTAssertTrue(FractionalIndex.isValid(beforeOne))

        let afterMax = FractionalIndex.between("z", nil)
        XCTAssertGreaterThan(afterMax, "z")
        XCTAssertTrue(FractionalIndex.isValid(afterMax))
    }

    func testFractionalIndexDeepBisectionMaintainsStrictOrder() {
        var low = FractionalIndex.between(nil, nil)
        let high = FractionalIndex.between(low, nil)
        for _ in 0..<100 {
            let mid = FractionalIndex.between(low, high)
            XCTAssertTrue(FractionalIndex.isValid(mid))
            XCTAssertLessThan(low, mid)
            XCTAssertLessThan(mid, high)
            low = mid
        }
    }

    func testUUIDv7FormatAndMonotonicOrdering() {
        let now = Date()
        var previous = ""
        for _ in 0..<500 {
            let id = UUIDv7.generate(now: now)
            XCTAssertEqual(id.count, 36)
            let parts = id.split(separator: "-")
            XCTAssertEqual(parts.count, 5)
            XCTAssertEqual(parts[2].first, "7", "Expected version 7 nibble in \(id)")
            XCTAssertTrue(["8", "9", "a", "b"].contains(String(parts[3].first ?? " ")), "Expected RFC 9562 variant in \(id)")
            if !previous.isEmpty {
                XCTAssertLessThan(previous, id, "UUIDv7 must stay monotonically increasing within same ms")
            }
            previous = id
        }
        let ts = UUIDv7.extractTimestampMillis(from: previous)
        XCTAssertNotNil(ts)
        let expectedMs = UInt64(now.timeIntervalSince1970 * 1000.0)
        XCTAssertGreaterThanOrEqual(ts ?? 0, expectedMs)
    }

    func testOfflineWorkspaceStorePersistsAcrossReinstantiation() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store1 = OfflineWorkspaceStore(directoryURL: dir)
        let (todoA, _) = try await store1.createTodoOffline(title: "First task")
        let (todoB, _) = try await store1.createTodoOffline(title: "Second task")
        _ = try await store1.reorderTodoOffline(id: todoA.id, beforeID: nil, afterID: todoB.id)
        _ = try await store1.saveNoteOffline(path: "Workshop", name: "Workshop", text: "Offline draft", baseRev: "2")
        let upload = try await store1.queueUpload(filename: "receipt.pdf", data: Data([0x25, 0x50, 0x44, 0x46]))

        let store2 = OfflineWorkspaceStore(directoryURL: dir)
        let loadedTodos = await store2.activeTodos()
        XCTAssertEqual(loadedTodos.map(\.id), [todoA.id, todoB.id])
        XCTAssertNotNil(loadedTodos.first?.sortKey)
        XCTAssertNotNil(loadedTodos.first?.fieldClocks)

        let loadedNote = await store2.cachedNotePage(path: "Workshop")
        XCTAssertEqual(loadedNote?.text, "Offline draft")
        XCTAssertEqual(loadedNote?.rev, "2")

        let loadedOutbox = await store2.outbox()
        XCTAssertEqual(loadedOutbox.count, 4)

        let loadedUploads = await store2.pendingUploads()
        XCTAssertEqual(loadedUploads.count, 1)
        XCTAssertEqual(loadedUploads.first?.id, upload.id)
        let bytes = await store2.readUploadData(id: upload.id)
        XCTAssertEqual(bytes, Data([0x25, 0x50, 0x44, 0x46]))
    }

    func testOutboxIdempotencyHandlesDuplicateOpCleanly() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir)
        let transport = MockSyncTransport()
        let (_, op) = try await store.createTodoOffline(title: "Idempotent task")
        let clientID = await store.clientID()

        let first = try await transport.pushSyncOps(SyncPushRequest(clientID: clientID, ops: [op]))
        XCTAssertEqual(first.results.first?.status, "applied")

        // Pushing the same op_id again returns duplicate and creates no second todo.
        let second = try await transport.pushSyncOps(SyncPushRequest(clientID: clientID, ops: [op]))
        XCTAssertEqual(second.results.first?.status, "duplicate")

        _ = try await store.recordPushResults(second)
        let remainingOutbox = await store.outbox()
        XCTAssertTrue(remainingOutbox.isEmpty)
        let serverTodos = await transport.currentServerTodos()
        XCTAssertEqual(serverTodos.count, 1)
    }

    func testConcurrentPerFieldClockMergePreservesIndependentEdits() {
        var local = TodoItem(
            id: "t-merge",
            title: "Original title",
            sortKey: "V",
            fieldClocks: [
                "title": "2026-12-09T10:00:00.000000000Z",
                "done": "2026-12-09T10:02:00.000000000Z",
            ]
        )
        local.done = true

        var remote = TodoItem(
            id: "t-merge",
            title: "Renamed on desktop",
            sortKey: "V",
            fieldClocks: [
                "title": "2026-12-09T10:01:00.000000000Z",
                "done": "2026-12-09T10:00:00.000000000Z",
            ]
        )
        remote.done = false

        let merged = SyncMerge.mergeTodo(local: local, remote: remote)
        XCTAssertEqual(merged.title, "Renamed on desktop")
        XCTAssertTrue(merged.done)
        XCTAssertEqual(merged.fieldClocks?["title"], "2026-12-09T10:01:00.000000000Z")
        XCTAssertEqual(merged.fieldClocks?["done"], "2026-12-09T10:02:00.000000000Z")
    }

    func testDecodesGoBackendPullAndPushWireFormat() throws {
        let pullJSON = """
        {
          "protocol_version": 1,
          "cursor": 7,
          "server_time": "2026-12-09T14:00:00Z",
          "todos": [
            {
              "id": "todo-1",
              "title": "Review invoice",
              "done": false,
              "sort_key": "V",
              "field_clocks": {"title": "2026-12-09T14:00:00.000000000Z"},
              "deleted_at": "",
              "sync_rev": 7
            }
          ],
          "notes": [
            {"path": "Workshop", "rev": 4, "updated_at": "2026-12-09T14:00:00Z", "deleted": false}
          ],
          "documents": [
            {"id": "d1", "title": "Invoice", "doc_type": "invoice", "folder": "Tax", "updated_at": "2026-12-09T14:00:00Z", "state": "filed"}
          ],
          "chats": [
            {"id": "c1", "title": "Morning check", "updated_at": "2026-12-09T14:00:00Z"}
          ]
        }
        """
        let decoder = TonaJSONCoding.makeDecoder()
        let pull = try decoder.decode(SyncPullResponse.self, from: Data(pullJSON.utf8))
        XCTAssertEqual(pull.protocolVersion, 1)
        XCTAssertEqual(pull.cursor, 7)
        XCTAssertEqual(pull.todos.first?.id, "todo-1")
        XCTAssertNil(pull.todos.first?.deletedAt)
        XCTAssertEqual(pull.notes.first?.rev, "4")
        XCTAssertEqual(pull.documents.first?.displayTitle, "Invoice")
        XCTAssertEqual(pull.chats.first?.title, "Morning check")

        let pushJSON = """
        {
          "protocol_version": 1,
          "cursor": 8,
          "server_time": "2026-12-09T14:01:00Z",
          "results": [
            {"op_id": "op-1", "status": "conflict_copy", "entity_id": "Workshop", "conflict_path": "Workshop (Offline conflict 2026-12-09 1401)", "note_rev": 4, "error": ""}
          ]
        }
        """
        let push = try decoder.decode(SyncPushResponse.self, from: Data(pushJSON.utf8))
        XCTAssertEqual(push.protocolVersion, 1)
        XCTAssertEqual(push.cursor, 8)
        XCTAssertEqual(push.results.first?.status, "conflict_copy")
        XCTAssertTrue(push.results.first?.isCompleted ?? false)
        XCTAssertEqual(push.results.first?.conflictCopy, "Workshop (Offline conflict 2026-12-09 1401)")
        XCTAssertEqual(push.results.first?.rev, "4")
    }

    func testNoteConflictCopySurfacedLosslesslyOnReconnect() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir)
        let initialNote = CachedNote(path: "Tax Notes", name: "Tax Notes", text: "v1", rev: "1")
        try await store.seedIfEmpty(todos: [], notes: [initialNote], documents: [], chats: [])

        let transport = MockSyncTransport(notes: [
            CachedNote(path: "Tax Notes", name: "Tax Notes", text: "Desktop updated v2", rev: "2"),
        ])
        let engine = SyncEngine(store: store, transport: transport, initialOffline: true)

        _ = try await engine.saveNote(path: "Tax Notes", name: "Tax Notes", text: "Mobile offline edit", baseRev: "1")
        let offlineSnap = await engine.snapshot()
        XCTAssertEqual(offlineSnap.syncState, .offline(pending: 1))

        await engine.setManualOffline(false)
        let syncedSnap = await engine.snapshot()
        XCTAssertEqual(syncedSnap.pendingCount, 0)
        XCTAssertEqual(syncedSnap.conflictNotices.count, 1)
        XCTAssertEqual(syncedSnap.conflictNotices.first?.originalPath, "Tax Notes")
        XCTAssertTrue(syncedSnap.conflictNotices.first?.conflictCopyPath.contains("conflict") ?? false)

        let serverNotes = await transport.currentServerNotes()
        XCTAssertEqual(serverNotes.count, 2, "Original note and lossless conflict copy must both exist")
    }

    func testOfflineToReconnectFlushesOutboxAndPendingUploads() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir)
        let transport = MockSyncTransport.seededForTesting()
        let engine = SyncEngine(store: store, transport: transport, initialOffline: true)

        let initialDelta = try await transport.pullSyncDelta(since: 0)
        try await store.applyPullDelta(initialDelta)

        // Work completely offline: create, toggle, reorder, edit note, and queue camera scan.
        let created = try await engine.createTodo(title: "Offline checklist item")
        _ = try await engine.toggleTodo(id: created.id)
        let active = await store.activeTodos()
        if active.count >= 2 {
            _ = try await engine.reorderTodo(id: active[1].id, beforeID: nil, afterID: active[0].id)
        }
        _ = try await engine.saveNote(
            path: "Helios-9 Maintenance Log",
            name: "Helios-9 Maintenance Log",
            text: "Updated offline note content",
            baseRev: "3"
        )
        let uploadOutcome = try await engine.queueDocumentUpload(
            filename: "offline-scan.pdf",
            data: Data("PDF-BYTES".utf8)
        )
        XCTAssertNil(uploadOutcome.uploadedDocument)

        let beforeReconnect = await engine.snapshot()
        XCTAssertFalse(beforeReconnect.isOnline)
        XCTAssertEqual(beforeReconnect.pendingOpsCount, 4)
        XCTAssertEqual(beforeReconnect.pendingUploadsCount, 1)
        XCTAssertEqual(beforeReconnect.pendingCount, 5)
        XCTAssertEqual(beforeReconnect.syncState, .offline(pending: 5))

        // Reconnect: engine pushes outbox, uploads queued PDF, and pulls delta.
        await engine.setManualOffline(false)
        let afterReconnect = await engine.snapshot()
        XCTAssertTrue(afterReconnect.isOnline)
        XCTAssertEqual(afterReconnect.pendingCount, 0)
        XCTAssertEqual(afterReconnect.syncState, .synced)

        let uploadedNames = await transport.uploadedFilenames
        XCTAssertEqual(uploadedNames, ["offline-scan.pdf"])
        let cachedDocs = await store.cachedDocuments().documents
        XCTAssertTrue(cachedDocs.contains(where: { $0.origName == "offline-scan.pdf" }))
    }

    func testOfflineStoreResetClearsAllCachedWorkspaceStateAndUploads() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir)
        _ = try await store.createTodoOffline(title: "Private task")
        _ = try await store.saveNoteOffline(path: "Secret", name: "Secret", text: "Private body", baseRev: "1")
        let upload = try await store.queueUpload(filename: "private.pdf", data: Data("SECRET".utf8))
        let preResetData = await store.readUploadData(id: upload.id)
        XCTAssertNotNil(preResetData)

        try await store.reset()

        let activeTodos = await store.activeTodos()
        let notes = await store.cachedNoteNodes()
        let outbox = await store.outbox()
        let pendingUploads = await store.pendingUploads()
        let uploadData = await store.readUploadData(id: upload.id)
        XCTAssertTrue(activeTodos.isEmpty)
        XCTAssertTrue(notes.isEmpty)
        XCTAssertTrue(outbox.isEmpty)
        XCTAssertTrue(pendingUploads.isEmpty)
        XCTAssertNil(uploadData)
    }

    func testShareInboxHandoffDrainsIntoPendingUploadsAndSyncs() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let sourceURL = dir.appendingPathComponent("source-invoice.pdf")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let payload = Data("%PDF-1.7-share-inbox".utf8)
        try payload.write(to: sourceURL, options: [.atomic])

        let stagedMeta = try ShareInbox.enqueueFile(
            at: sourceURL,
            filename: "invoice.pdf",
            mimeType: "application/pdf",
            targetOrigin: "http://192.168.1.50:8667",
            baseDirectory: dir
        )
        XCTAssertEqual(stagedMeta.filename, "invoice.pdf")
        XCTAssertEqual(stagedMeta.byteCount, payload.count)

        let store = OfflineWorkspaceStore(directoryURL: dir)
        let ingested = try await store.drainShareInbox(expectedOrigin: "http://192.168.1.50:8667")
        XCTAssertEqual(ingested.count, 1)
        XCTAssertEqual(ingested.first?.id, stagedMeta.id)
        XCTAssertEqual(ingested.first?.filename, "invoice.pdf")

        let readBack = await store.readUploadData(id: stagedMeta.id)
        XCTAssertEqual(readBack, payload)

        // Second drain must be a no-op because consumed inbox files were removed.
        let secondDrain = try await store.drainShareInbox(expectedOrigin: "http://192.168.1.50:8667")
        XCTAssertTrue(secondDrain.isEmpty)

        // SyncEngine flushes the drained upload cleanly.
        let transport = MockSyncTransport()
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let snap = await engine.syncNow()
        XCTAssertEqual(snap.pendingUploadsCount, 0)
        let uploadedNames = await transport.uploadedFilenames
        XCTAssertEqual(uploadedNames, ["invoice.pdf"])
    }

    func testMergeRemoteNotesPreservesCachedRevForTreeStubs() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir)
        try await store.cacheNotePage(NotePage(path: "Workshop", name: "Workshop", text: "Full body v5", rev: "5"))

        // Simulate WorkspaceViewModel.loadNotes() caching tree-only stubs with empty body and empty/placeholder rev.
        let stubWithEmptyRev = CachedNote(path: "Workshop", name: "Workshop", text: "", rev: "", snippet: "Full body")
        try await store.cacheRemoteSnapshot(notes: [stubWithEmptyRev])

        let afterEmptyStub = await store.cachedNotePage(path: "Workshop")
        XCTAssertEqual(afterEmptyStub?.rev, "5")
        XCTAssertEqual(afterEmptyStub?.text, "Full body v5")

        // Even a tree stub carrying placeholder rev "1" must not downgrade cached rev when text is empty.
        let stubWithOneRev = CachedNote(path: "Workshop", name: "Workshop", text: "", rev: "1", snippet: "Updated snippet")
        try await store.cacheRemoteSnapshot(notes: [stubWithOneRev])

        let afterOneStub = await store.cachedNotePage(path: "Workshop")
        XCTAssertEqual(afterOneStub?.rev, "5")
        XCTAssertEqual(afterOneStub?.text, "Full body v5")
    }

    func testConcurrentMutationDuringActiveSyncTriggersResyncLoop() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir)
        let delayedTransport = DelayedSyncTransport()
        let engine = SyncEngine(store: store, transport: delayedTransport, initialOffline: false)

        // Enqueue first item offline so syncNow() starts with real work to push.
        _ = try await store.createTodoOffline(title: "First batch task")

        let firstSyncTask = Task {
            await engine.syncNow()
        }

        // Wait until first push is in-flight, then enqueue a concurrent mutation and trigger syncNow().
        await delayedTransport.waitUntilFirstPushStarted()
        _ = try await store.createTodoOffline(title: "Concurrent edit during sync")
        let concurrentSnap = await engine.syncNow()
        XCTAssertEqual(concurrentSnap.syncState, .syncing)

        await delayedTransport.releaseFirstPush()
        let finalSnap = await firstSyncTask.value

        XCTAssertEqual(finalSnap.pendingOpsCount, 0)
        XCTAssertEqual(finalSnap.syncState, .synced)
        let remainingOutbox = await store.outbox()
        XCTAssertTrue(remainingOutbox.isEmpty)
        let totalPushed = await delayedTransport.pushedTitles
        XCTAssertEqual(totalPushed.count, 2)
        XCTAssertTrue(totalPushed.contains("First batch task"))
        XCTAssertTrue(totalPushed.contains("Concurrent edit during sync"))
    }

    func testQueueDocumentUploadFlushesExactlyOnceViaSyncNow() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir)
        let transport = MockSyncTransport()
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        let outcome = try await engine.queueDocumentUpload(
            filename: "receipt-once.pdf",
            data: Data("%PDF-once".utf8)
        )
        XCTAssertNotNil(outcome.uploadedDocument)
        XCTAssertEqual(outcome.uploadedDocument?.origName, "receipt-once.pdf")

        let uploadedNames = await transport.uploadedFilenames
        XCTAssertEqual(uploadedNames, ["receipt-once.pdf"])
        let remainingUploads = await store.pendingUploads()
        XCTAssertTrue(remainingUploads.isEmpty)
    }
}

private actor DelayedSyncTransport: SyncTransportProtocol {
    private(set) var pushedTitles: [String] = []
    private var firstPushStarted = false
    private var firstPushReleased = false
    private var firstPushWaiters: [CheckedContinuation<Void, Never>] = []
    private var firstPushGate: CheckedContinuation<Void, Never>?
    private var cursor: Int64 = 0

    func waitUntilFirstPushStarted() async {
        if firstPushStarted { return }
        await withCheckedContinuation { continuation in
            firstPushWaiters.append(continuation)
        }
    }

    func releaseFirstPush() {
        firstPushReleased = true
        firstPushGate?.resume()
        firstPushGate = nil
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        if !firstPushStarted {
            firstPushStarted = true
            let waiters = firstPushWaiters
            firstPushWaiters = []
            for waiter in waiters {
                waiter.resume()
            }
            if !firstPushReleased {
                await withCheckedContinuation { continuation in
                    firstPushGate = continuation
                }
            }
        }
        var results: [SyncPushResultItem] = []
        for op in request.ops {
            cursor += 1
            if let title = op.payload.title {
                pushedTitles.append(title)
            }
            results.append(SyncPushResultItem(opID: op.opID, status: "applied", entityID: op.entityID, syncRev: cursor))
        }
        return SyncPushResponse(cursor: cursor, results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        SyncPullResponse(cursor: self.cursor, epoch: epoch)
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        TonaDocument(id: "doc-\(filename)", origName: filename, title: filename, folder: "Inbox", docDate: "Today", amount: "-")
    }
}
