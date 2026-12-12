// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class SyncProtocolAuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-sync-audit-\(UUID().uuidString)", isDirectory: true)
    }

    func testNoteSyncRevPreservedSeparatelyFromHexContentRev() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let decoder = TonaJSONCoding.makeDecoder()

        let pullJSON = """
        {
          "cursor": 7,
          "notes": [
            {"path": "Workshop", "rev": 7, "updated_at": "2026-12-10T10:00:00Z", "deleted": false}
          ]
        }
        """
        let delta = try decoder.decode(SyncPullResponse.self, from: Data(pullJSON.utf8))
        try await store.applyPullDelta(delta)

        // Older /api/notes/page without sync_rev must preserve numeric syncRev while storing hex contentRev.
        let pageWithoutSyncRev = NotePage(
            path: "Workshop",
            name: "Workshop",
            text: "# Workshop\nBody",
            rev: "a1b2c3d4e5f60708",
            syncRev: nil
        )
        try await store.cacheNotePage(pageWithoutSyncRev)
        let cachedAfterOldPage = await store.cachedNote(path: "Workshop")
        XCTAssertEqual(cachedAfterOldPage?.syncRev, 7)
        XCTAssertEqual(cachedAfterOldPage?.contentRev, "a1b2c3d4e5f60708")

        // Updated /api/notes/page with sync_rev updates both numeric syncRev and hex contentRev.
        let pageJSON = """
        {"path":"Workshop","name":"Workshop","text":"# Workshop\\nv2","rev":"deadbeef01234567","sync_rev":9}
        """
        let decodedPage = try decoder.decode(NotePage.self, from: Data(pageJSON.utf8))
        XCTAssertEqual(decodedPage.syncRev, 9)
        try await store.cacheNotePage(decodedPage)

        // Offline save must send numeric syncRev as base_rev and hex hash as content_rev.
        let (_, op) = try await store.saveNoteOffline(
            path: "Workshop",
            name: "Workshop",
            text: "# Workshop\nv3 offline",
            baseRev: decodedPage.rev,
            syncRev: decodedPage.syncRev
        )
        XCTAssertEqual(op.baseRev, 9)
        XCTAssertEqual(op.payload.contentRev, "deadbeef01234567")

        let pushJSON = """
        {
          "cursor": 10,
          "results": [
            {"op_id":"\(op.opID)","status":"applied","entity_id":"Workshop","note_rev":10}
          ]
        }
        """
        let pushResp = try decoder.decode(SyncPushResponse.self, from: Data(pushJSON.utf8))
        _ = try await store.recordPushResults(pushResp)

        let updatedNote = await store.cachedNote(path: "Workshop")
        XCTAssertEqual(updatedNote?.syncRev, 10)
    }

    func testDeletedDocumentAndChatTombstonesPurgeCaches() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let doc1 = TonaDocument(id: "d1", origName: "inv1.pdf", title: "Invoice 1", folder: "Tax", docDate: "2026-12-01", amount: "10.00")
        let doc2 = TonaDocument(id: "d2", origName: "inv2.pdf", title: "Invoice 2", folder: "Tax", docDate: "2026-12-02", amount: "20.00")
        let chat1 = ChatDetail(id: "c1", title: "Old thread", messages: [ChatMessage(role: "user", content: "hi")])
        let chat2 = ChatDetail(id: "c2", title: "Active thread", messages: [ChatMessage(role: "user", content: "stay")])
        let widget = CanvasWidget(id: "w1", type: "text", title: "Widget", content: CanvasContent(text: "stale"))

        try await store.seedIfEmpty(
            todos: [],
            notes: [],
            documents: [doc1, doc2],
            chats: [chat1.meta, chat2.meta],
            chatDetails: [chat1, chat2],
            widgets: ["c1": [widget], "c2": [widget]]
        )

        let tombstoneJSON = """
        {
          "cursor": 15,
          "documents": [
            {"id": "d1", "deleted": true}
          ],
          "chats": [
            {"id": "c1", "deleted": true}
          ]
        }
        """
        let delta = try TonaJSONCoding.makeDecoder().decode(SyncPullResponse.self, from: Data(tombstoneJSON.utf8))
        try await store.applyPullDelta(delta)

        let docs = await store.cachedDocuments().documents
        XCTAssertEqual(docs.map(\.id), ["d2"])

        let chats = await store.cachedChats()
        XCTAssertEqual(chats.map(\.id), ["c2"])
        let purgedDetail = await store.cachedChatDetail(id: "c1")
        let purgedWidgets = await store.cachedCanvasWidgets(chatID: "c1")
        let keptDetail = await store.cachedChatDetail(id: "c2")
        let keptWidgets = await store.cachedCanvasWidgets(chatID: "c2")
        XCTAssertNil(purgedDetail)
        XCTAssertTrue(purgedWidgets.isEmpty)
        XCTAssertNotNil(keptDetail)
        XCTAssertEqual(keptWidgets.count, 1)
    }

    func testFieldClocksUseCanonicalDueDateForBucketAndLabel() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let t1 = "2026-12-10T10:00:00.000000000Z"
        let t2 = "2026-12-10T10:05:00.000000000Z"

        let (created, createOp) = try await store.createTodoOffline(title: "Pay tax", dueBucket: "today", timestamp: t1)
        XCTAssertEqual(created.fieldClocks?["due_date"], t1)
        XCTAssertNil(created.fieldClocks?["due_bucket"])
        XCTAssertNil(created.fieldClocks?["due_label"])
        XCTAssertEqual(createOp.payload.fieldClocks?["due_date"], t1)
        XCTAssertNil(createOp.payload.fieldClocks?["due_bucket"])

        let updatedPair = try await store.updateTodoOffline(
            id: created.id,
            request: TodoUpdateRequest(dueDate: "Dec 15", dueBucket: "week"),
            timestamp: t2
        )
        let updated = try XCTUnwrap(updatedPair?.0)
        let patchOp = try XCTUnwrap(updatedPair?.1)
        XCTAssertEqual(updated.fieldClocks?["due_date"], t2)
        XCTAssertNil(updated.fieldClocks?["due_bucket"])
        XCTAssertNil(updated.fieldClocks?["due_label"])
        XCTAssertEqual(patchOp.payload.fieldClocks?["due_date"], t2)
        XCTAssertNil(patchOp.payload.fieldClocks?["due_bucket"])
        XCTAssertNil(patchOp.payload.fieldClocks?["due_label"])

        // Remote edit with newer "due_date" clock must win dueDate, dueBucket, and dueLabel together.
        var remote = updated
        remote.dueDate = "Dec 20"
        remote.dueBucket = "later"
        remote.dueLabel = "Dec 20"
        remote.fieldClocks = ["due_date": "2026-12-10T10:10:00.000000000Z"]
        var localWithLegacy = updated
        localWithLegacy.fieldClocks?["due_bucket"] = "2099-01-01T00:00:00.000000000Z"
        localWithLegacy.fieldClocks?["due_label"] = "2099-01-01T00:00:00.000000000Z"

        let merged = SyncMerge.mergeTodo(local: localWithLegacy, remote: remote)
        XCTAssertEqual(merged.dueDate, "Dec 20")
        XCTAssertEqual(merged.dueBucket, "later")
        XCTAssertEqual(merged.dueLabel, "Dec 20")
        XCTAssertNil(merged.fieldClocks?["due_bucket"])
        XCTAssertNil(merged.fieldClocks?["due_label"])
    }

    func testRejectedOutboxOpsAreQuarantinedAndNeverInfiniteRetry() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let (_, badOp) = try await store.createTodoOffline(title: "Invalid op")
        let (_, goodOp) = try await store.createTodoOffline(title: "Valid op")

        let transport = AuditMockSyncTransport(rejectOpIDs: [badOp.opID: "invalid todo payload"])
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        let snap1 = await engine.syncNow()
        XCTAssertEqual(snap1.pendingOpsCount, 0)
        XCTAssertEqual(snap1.rejectedOpsCount, 1)
        XCTAssertEqual(snap1.lastRejectedMessage, "invalid todo payload")

        let remainingOutbox = await store.outbox()
        XCTAssertTrue(remainingOutbox.isEmpty)
        let quarantined = await store.rejectedOps()
        XCTAssertEqual(quarantined.count, 1)
        XCTAssertEqual(quarantined.first?.opID, badOp.opID)
        let appliedIDs = await transport.appliedOpIDs
        XCTAssertEqual(appliedIDs, [goodOp.opID])

        // Second sync pass must not re-push the quarantined op.
        _ = await engine.syncNow()
        let pushCalls = await transport.pushBatchSizes
        XCTAssertEqual(pushCalls, [2])
    }

    func testBackupRestoreResetAnd410CursorResetPreserveOutbox() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let oldDoc = TonaDocument(id: "d-old", origName: "old.pdf", title: "Old", folder: "Tax", docDate: "2026-01-01", amount: "1.00")
        let oldChat = ChatDetail(id: "c-old", title: "Pre-restore", messages: [ChatMessage(role: "user", content: "old")])
        let oldWidget = CanvasWidget(id: "w-old", type: "text", title: "Old widget", content: CanvasContent(text: "x"))
        try await store.seedIfEmpty(
            todos: [TodoItem(id: "t-old", title: "Pre-restore todo", syncRev: 50)],
            notes: [CachedNote(path: "OldNote", name: "OldNote", text: "old", rev: "5", syncRev: 5)],
            documents: [oldDoc],
            chats: [oldChat.meta],
            chatDetails: [oldChat],
            widgets: ["c-old": [oldWidget]]
        )
        try await store.applyPullDelta(SyncPullResponse(cursor: 50, epoch: "epoch-1", reset: false))

        // Enqueue an offline op that must survive a backup-restore reset.
        let (localTodo, pendingOp) = try await store.createTodoOffline(title: "Local unsynced task")

        let restoredTodo = TodoItem(id: "t-restored", title: "Restored todo", syncRev: 12)
        let restoredDoc = TonaDocument(id: "d-restored", origName: "restored.pdf", title: "Restored", folder: "Inbox", docDate: "2026-12-01", amount: "5.00")
        let restoredPull = SyncPullResponse(
            cursor: 12,
            epoch: "epoch-2",
            reset: true,
            todos: [restoredTodo],
            notes: [CachedNote(path: "RestoredNote", name: "RestoredNote", text: "clean", rev: "2", syncRev: 2)],
            documents: [restoredDoc],
            chats: []
        )
        try await store.applyPullDelta(restoredPull)

        let cursorAfterReset = await store.syncCursor()
        let epochAfterReset = await store.syncEpoch()
        let todosAfterReset = await store.activeTodos()
        let docsAfterReset = await store.cachedDocuments().documents
        let outboxAfterReset = await store.outbox()
        let oldChatDetail = await store.cachedChatDetail(id: "c-old")
        let oldWidgets = await store.cachedCanvasWidgets(chatID: "c-old")

        XCTAssertEqual(cursorAfterReset, 12)
        XCTAssertEqual(epochAfterReset, "epoch-2")
        XCTAssertEqual(Set(todosAfterReset.map(\.id)), Set([localTodo.id, "t-restored"]))
        XCTAssertEqual(docsAfterReset.map(\.id), ["d-restored"])
        XCTAssertEqual(outboxAfterReset.map(\.opID), [pendingOp.opID])
        XCTAssertNil(oldChatDetail)
        XCTAssertTrue(oldWidgets.isEmpty)

        // Verify HTTP 410 triggers automatic full re-pull from cursor 0 with epoch nil.
        let transport = AuditMockSyncTransport(
            return410OnFirstPull: true,
            pullResponse: SyncPullResponse(
                cursor: 4,
                epoch: "epoch-3",
                reset: false,
                todos: [TodoItem(id: "t-410", title: "After 410", syncRev: 4)]
            )
        )
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let snap = await engine.syncNow()
        XCTAssertEqual(snap.syncState, .synced)

        let pullLog = await transport.pullCalls
        XCTAssertEqual(pullLog.count, 2)
        XCTAssertEqual(pullLog[0].cursor, 12)
        XCTAssertEqual(pullLog[0].epoch, "epoch-2")
        XCTAssertEqual(pullLog[1].cursor, 0)
        XCTAssertNil(pullLog[1].epoch)

        let finalCursor = await store.syncCursor()
        let finalEpoch = await store.syncEpoch()
        let finalTodos = await store.activeTodos()
        XCTAssertEqual(finalCursor, 4)
        XCTAssertEqual(finalEpoch, "epoch-3")
        XCTAssertEqual(finalTodos.map(\.id), ["t-410"])
    }

    func testOutboxPushChunks205OpsIntoBatchesOfAtMost100() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        for i in 0..<205 {
            _ = try await store.createTodoOffline(title: "Batch task \(i)")
        }
        let initialOutboxCount = await store.outbox().count
        XCTAssertEqual(initialOutboxCount, 205)

        let transport = AuditMockSyncTransport()
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let snap = await engine.syncNow()

        XCTAssertEqual(snap.syncState, .synced)
        XCTAssertEqual(snap.pendingOpsCount, 0)
        let batchSizes = await transport.pushBatchSizes
        XCTAssertEqual(batchSizes, [100, 100, 5])
        let remaining = await store.outbox()
        XCTAssertTrue(remaining.isEmpty)
    }

    func testHTTPClientPullSyncSendsEpochQueryParamAndDecodesReset() async throws {
        let session = PairedSession(
            serverName: "Home Host",
            baseURL: try XCTUnwrap(URL(string: "http://192.168.1.50:8667")),
            cookieHeader: "tona_app_8667=tok",
            transport: .lan
        )
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [AuditMockURLProtocol.self]
        let urlSession = URLSession(configuration: config)
        let client = TonaHTTPClient(pairedSession: session, urlSession: urlSession)

        var capturedQuery: String?
        AuditMockURLProtocol.handler = { request in
            capturedQuery = request.url?.query
            let body = #"{"cursor":3,"epoch":"ep-new","reset":true,"todos":[],"notes":[],"documents":[],"chats":[]}"#
            let resp = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (resp, Data(body.utf8))
        }
        defer { AuditMockURLProtocol.handler = nil }

        let delta = try await client.pullSyncDelta(since: 42, epoch: "ep-old")
        XCTAssertEqual(capturedQuery, "since=42&epoch=ep-old")
        XCTAssertEqual(delta.cursor, 3)
        XCTAssertEqual(delta.epoch, "ep-new")
        XCTAssertTrue(delta.reset)
    }
}

private actor AuditMockSyncTransport: SyncTransportProtocol {
    struct PullCall: Equatable {
        let cursor: Int64
        let epoch: String?
    }

    let rejectOpIDs: [String: String]
    var return410OnFirstPull: Bool
    let pullResponse: SyncPullResponse

    private(set) var pushBatchSizes: [Int] = []
    private(set) var appliedOpIDs: [String] = []
    private(set) var pullCalls: [PullCall] = []
    private var cursor: Int64 = 0

    init(
        rejectOpIDs: [String: String] = [:],
        return410OnFirstPull: Bool = false,
        pullResponse: SyncPullResponse = SyncPullResponse(cursor: 0)
    ) {
        self.rejectOpIDs = rejectOpIDs
        self.return410OnFirstPull = return410OnFirstPull
        self.pullResponse = pullResponse
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        pushBatchSizes.append(request.ops.count)
        var results: [SyncPushResultItem] = []
        for op in request.ops {
            if let reason = rejectOpIDs[op.opID] {
                results.append(SyncPushResultItem(opID: op.opID, status: "rejected", entityID: op.entityID, message: reason))
            } else {
                cursor += 1
                appliedOpIDs.append(op.opID)
                results.append(SyncPushResultItem(opID: op.opID, status: "applied", entityID: op.entityID, syncRev: cursor))
            }
        }
        return SyncPushResponse(cursor: cursor, results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        pullCalls.append(PullCall(cursor: cursor, epoch: epoch))
        if return410OnFirstPull {
            return410OnFirstPull = false
            throw TonaAPIError(statusCode: 410, code: "cursor_reset", message: "Cursor expired")
        }
        return pullResponse
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        TonaDocument(id: "doc-\(filename)", origName: filename, title: filename, folder: "Inbox", docDate: "Today", amount: "-")
    }
}

private final class AuditMockURLProtocol: URLProtocol, @unchecked Sendable {
    static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handler else {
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
